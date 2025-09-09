# import os
# import math
# import time
# import json
# import torch
# import torch.nn as nn
# import numpy as np
# from torch.utils.data import Dataset, DataLoader, random_split, Subset
# from qiskit import QuantumCircuit
# from qiskit.quantum_info import Operator
# import matplotlib.pyplot as plt
# from datetime import datetime

# print("starting script")
# print("starting script")
# print("checking CUDA…", flush=True)
# print("torch.cuda.is_available():", torch.cuda.is_available(), flush=True)
# print("importing mamba_ssm…", flush=True)
# from mamba_ssm import Mamba
# print("imported mamba_ssm", flush=True)
# import torch
# print(torch.version.cuda, torch.cuda.get_device_name(0))
# x = torch.tensor([1.0], device="cuda")
# torch.cuda.synchronize()
# print("CUDA ok")



# # =========================================================
# # GPU-ONLY
# # =========================================================
# if not torch.cuda.is_available():
#     raise RuntimeError("CUDA GPU required. Enable GPU and try again.")
# device = torch.device("cuda")

# # =========================================================
# # Mamba-SSM (pip install mamba-ssm)
# # =========================================================
# from mamba_ssm import Mamba

# # =========================================================
# # Mixed precision (kept OFF unless you set AMP_DTYPE)
# # =========================================================
# from torch.amp import GradScaler, autocast
# AMP_DTYPE = torch.bfloat16  # set to torch.bfloat16 if you want AMP later

# # =========================================================
# # Debug controls
# # =========================================================
# DEBUG_EVERY_FORWARD = False  # set True to print shapes on every forward() call

# # =========================================================
# # Constants
# # =========================================================
# GATE_ENCODING = {
#     "I": 0, "H": 1, "RX": 2, "RY": 3, "RZ": 4,
#     "X": 5, "Y": 6, "Z": 7,
#     "CX": 8, "CY": 9, "CZ": 10
# }
# GATE_DECODING = {v: k for k, v in GATE_ENCODING.items()}

# MAX_QUBITS   = 5
# MAX_GATES    = 30   # dataset labels stored as MAX_GATES*4
# NEW_SAMPLES_PER_RUN = 250000

# SEED = 1337
# def seed_everything(seed: int = 1337):
#     import random, numpy as np, torch
#     random.seed(seed)
#     np.random.seed(seed)
#     torch.manual_seed(seed)
#     torch.cuda.manual_seed_all(seed)
#     torch.backends.cudnn.deterministic = True
#     torch.backends.cudnn.benchmark = False

# # =========================================================
# # Penalty for invalid two-qubit predictions (control == target)
# # =========================================================
# TWOQ_SIGMA   = 0.45
# TWOQ_MARGIN  = 0.5
# TWOQ_LAMBDA  = 0.25

# # ---------------- Penalty helpers ----------------
# def _gaussian_bump(x: torch.Tensor, center: float, sigma: float) -> torch.Tensor:
#     return torch.exp(-0.5 * ((x - center) / sigma) ** 2)

# def two_qubit_soft_mask(gtype_raw: torch.Tensor, sigma: float = TWOQ_SIGMA) -> torch.Tensor:
#     m = (_gaussian_bump(gtype_raw, 8.0, sigma) +
#          _gaussian_bump(gtype_raw, 9.0, sigma) +
#          _gaussian_bump(gtype_raw, 10.0, sigma))
#     return torch.clamp(m, 0.0, 1.0)

# def same_qubit_hinge(qubit_raw: torch.Tensor, target_raw: torch.Tensor,
#                      margin: float = TWOQ_MARGIN) -> torch.Tensor:
#     return torch.relu(margin - torch.abs(qubit_raw - target_raw))

# # =========================================================
# # Helpers
# # =========================================================
# def ts() -> str:
#     return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

# def ts_tag() -> str:
#     return datetime.now().strftime("%Y%m%d_%H%M%S")

# def ensure_dir(path: str):
#     os.makedirs(path, exist_ok=True)

# def ensure_parent_dir(filepath: str):
#     parent = os.path.dirname(filepath)
#     if parent:
#         os.makedirs(parent, exist_ok=True)

# def reverse_qubit_order(U):
#     n = int(np.log2(U.shape[0]))
#     def bit_reversed(i): return int(f"{i:0{n}b}"[::-1], 2)
#     perm = [bit_reversed(i) for i in range(2**n)]
#     return U[np.ix_(perm, perm)]

# def normalize_angle(angle: float) -> float:
#     a = float(angle)
#     a = ((a + math.pi) % (2 * math.pi)) - math.pi
#     return a / math.pi

# def denormalize_angle(a_norm: float) -> float:
#     return float(a_norm) * math.pi

# def create_random_circuit_fixed_len(num_qubits: int, exact_gates: int):
#     if num_qubits < 1:
#         raise ValueError("num_qubits must be >= 1")
#     qc = QuantumCircuit(num_qubits)
#     rows = []
#     oneq_gates = ["H", "RX", "RY", "RZ", "X", "Y", "Z"]
#     twoq_gates = ["CX", "CY", "CZ"] if num_qubits >= 2 else []
#     allowed_gates = oneq_gates + twoq_gates
#     for _ in range(exact_gates):
#         gate_name = np.random.choice(allowed_gates)
#         qb = int(np.random.randint(0, num_qubits))
#         angle = np.random.uniform(0, 2 * math.pi)
#         tgt = -1
#         if gate_name == "H":
#             qc.h(qb); ang_norm = 0.0
#         elif gate_name == "RX":
#             qc.rx(angle, qb); ang_norm = normalize_angle(angle)
#         elif gate_name == "RY":
#             qc.ry(angle, qb); ang_norm = normalize_angle(angle)
#         elif gate_name == "RZ":
#             qc.rz(angle, qb); ang_norm = normalize_angle(angle)
#         elif gate_name == "X":
#             qc.x(qb); ang_norm = 0.0
#         elif gate_name == "Y":
#             qc.y(qb); ang_norm = 0.0
#         elif gate_name == "Z":
#             qc.z(qb); ang_norm = 0.0
#         elif gate_name in ("CX", "CY", "CZ"):
#             candidates = [q for q in range(num_qubits) if q != qb]
#             if candidates:
#                 tgt = int(np.random.choice(candidates))
#                 if gate_name == "CX": qc.cx(qb, tgt)
#                 elif gate_name == "CY": qc.cy(qb, tgt)
#                 else: qc.cz(qb, tgt)
#                 ang_norm = 0.0
#             else:
#                 gate_name = "H"; qc.h(qb); ang_norm = 0.0; tgt = -1
#         else:
#             gate_name = "H"; qc.h(qb); ang_norm = 0.0; tgt = -1
#         rows.append([GATE_ENCODING[gate_name], qb, ang_norm, tgt])
#     return qc, rows

# def pad_rows_to_max_gates(rows, max_gates: int):
#     r = torch.tensor(rows, dtype=torch.float32)
#     G_old = r.shape[0]
#     if G_old > max_gates:
#         r = r[:max_gates]
#     elif G_old < max_gates:
#         pad_n = max_gates - G_old
#         pad = torch.tensor([[GATE_ENCODING["I"], 0.0, 0.0, -1.0]] * pad_n, dtype=torch.float32)
#         r = torch.cat([r, pad], dim=0)
#     return r  # [max_gates, 4]

# def is_padded_row(row):
#     return (
#         int(round(float(row[0]))) == GATE_ENCODING["I"] and
#         abs(float(row[1])) < 1e-6 and
#         abs(float(row[2])) < 1e-6 and
#         int(round(float(row[3]))) == -1
#     )

# # =========================================================
# # Vector -> Circuit (decoder)
# # =========================================================
# # def vector_to_circuit(circuit_vector, num_qubits, eps_gate=0.35, eps_angle=0.15):
# #     qc = QuantumCircuit(num_qubits)
# #     circuit_vector = np.asarray(circuit_vector, dtype=np.float32)
# #     if circuit_vector.ndim == 1:
# #         assert circuit_vector.size % 4 == 0, "vector_to_circuit expects multiple of 4"
# #         circuit_vector = circuit_vector.reshape(-1, 4)
# #     for gtype_raw, qb_raw, ang_norm, tgt_raw in circuit_vector:
# #         gtype_clamped = np.clip(gtype_raw, 0.0, max(GATE_DECODING.keys()))
# #         qb_clamped    = np.clip(qb_raw,   0.0, num_qubits - 1)
# #         tgt_clamped   = np.clip(tgt_raw, -1.0, num_qubits - 1)
# #         if (abs(gtype_clamped - 0.0) < eps_gate and
# #             abs(qb_clamped - 0.0)    < eps_gate and
# #             abs(ang_norm)            < eps_angle and
# #             abs(tgt_clamped + 1.0)   < eps_gate):
# #             continue
# #         gate_type = int(round(gtype_clamped))
# #         qubit     = int(round(qb_clamped))
# #         tgt       = int(round(tgt_clamped))
# #         angle = float(ang_norm) * math.pi
# #         name = GATE_DECODING.get(gate_type, "I")
# #         if name not in ("RX", "RY", "RZ"):
# #             angle = 0.0
# #         if name in ("CX", "CY", "CZ"):
# #             if tgt < 0 or tgt >= num_qubits or tgt == qubit:
# #                 continue
# #         if name == "H":   qc.h(qubit)
# #         elif name == "RX": qc.rx(angle, qubit)
# #         elif name == "RY": qc.ry(angle, qubit)
# #         elif name == "RZ": qc.rz(angle, qubit)
# #         elif name == "X":  qc.x(qubit)
# #         elif name == "Y":  qc.y(qubit)
# #         elif name == "Z":  qc.z(qubit)
# #         elif name == "CX": qc.cx(qubit, tgt)
# #         elif name == "CY": qc.cy(qubit, tgt)
# #         elif name == "CZ": qc.cz(qubit, tgt)
# #     return qc

# def vector_to_circuit(circuit_vector, num_qubits, eps_gate=0.35, eps_angle=0.15):
#     """
#     Decode a [L,4] or flat vector into a QuantumCircuit.
#     - ONE-QUBIT gates ignore the 'target' value even if it's not -1.
#     - TWO-QUBIT gates (CX, CY, CZ) require a valid 'target' != qubit.
#     """
#     ONEQ = {"H", "RX", "RY", "RZ", "X", "Y", "Z"}
#     TWOQ = {"CX", "CY", "CZ"}

#     qc = QuantumCircuit(num_qubits)
#     circuit_vector = np.asarray(circuit_vector, dtype=np.float32)
#     if circuit_vector.ndim == 1:
#         assert circuit_vector.size % 4 == 0, "vector_to_circuit expects multiple of 4"
#         circuit_vector = circuit_vector.reshape(-1, 4)

#     max_code = max(GATE_DECODING.keys())

#     for gtype_raw, qb_raw, ang_norm, tgt_raw in circuit_vector:
#         # Clamp raw values and snap to valid ranges/indices
#         gtype_clamped = float(np.clip(gtype_raw, 0.0, float(max_code)))
#         qb_clamped    = float(np.clip(qb_raw,   0.0, float(num_qubits - 1)))
#         tgt_clamped   = float(np.clip(tgt_raw, -1.0, float(num_qubits - 1)))

#         # Fast path: skip an obvious "I,0,0,-1" padded row
#         if (abs(gtype_clamped - 0.0) < eps_gate and
#             abs(qb_clamped - 0.0)    < eps_gate and
#             abs(ang_norm)            < eps_angle and
#             abs(tgt_clamped + 1.0)   < eps_gate):
#             continue

#         # Snap to discrete indices (gate/qubits)
#         gate_type = int(np.rint(gtype_clamped))
#         qubit     = int(np.rint(qb_clamped))
#         target    = int(np.rint(tgt_clamped))  # may be -1 sentinel

#         # Map to gate name; fall back to identity if unknown
#         name = GATE_DECODING.get(gate_type, "I")

#         # Only RX/RY/RZ use angle; others force angle=0
#         angle = float(ang_norm) * math.pi if name in ("RX", "RY", "RZ") else 0.0

#         # Bounds safety for qubit index
#         if qubit < 0 or qubit >= num_qubits:
#             continue

#         # ONE-QUBIT gates: apply on 'qubit' and IGNORE 'target'
#         if name in ONEQ:
#             if name == "H":   qc.h(qubit)
#             elif name == "RX": qc.rx(angle, qubit)
#             elif name == "RY": qc.ry(angle, qubit)
#             elif name == "RZ": qc.rz(angle, qubit)
#             elif name == "X":  qc.x(qubit)
#             elif name == "Y":  qc.y(qubit)     # always single-qubit
#             elif name == "Z":  qc.z(qubit)
#             # 'I' or anything else: do nothing
#             continue

#         # TWO-QUBIT gates: require a valid distinct target
#         if name in TWOQ:
#             if target < 0 or target >= num_qubits or target == qubit:
#                 # invalid two-qubit specification; skip
#                 continue
#             if name == "CX": qc.cx(qubit, target)
#             elif name == "CY": qc.cy(qubit, target)
#             elif name == "CZ": qc.cz(qubit, target)
#             continue

#         # Unknown gate name => ignore (treat as identity)
#         # (No-op)
#     return qc


# def save_circuit_image(qc, filename):
#     ensure_parent_dir(filename)
#     qc.draw(output="mpl")
#     plt.savefig(filename, bbox_inches="tight")
#     plt.close()

# def save_loss_plot(train_losses, val_losses, save_path):
#     ensure_parent_dir(save_path)
#     plt.figure()
#     plt.plot(train_losses, label="Train Loss")
#     plt.plot(val_losses,  label="Val Loss")
#     plt.xlabel("Epoch")
#     plt.ylabel("MSE")
#     plt.title("Training & Validation Loss")
#     plt.grid(True); plt.legend()
#     plt.savefig(save_path, bbox_inches="tight")
#     plt.close()

# # =========================================================
# # Best-of-run unitary metric (Frobenius norm)
# # =========================================================
# def circuit_to_unitary(qc, reverse=True):
#     """
#     Build a unitary matrix from a QuantumCircuit.
#     reverse=True matches the dataset convention (reverse_qubit_order).
#     Returns a complex np.ndarray of shape [2**n, 2**n].
#     """
#     U = Operator(qc).data  # complex np array
#     if reverse:
#         U = reverse_qubit_order(U)
#     return U

# import math
# import numpy as np

# def avg_gate_fidelity(U_pred: np.ndarray, U_tgt: np.ndarray) -> float:
#     d = U_pred.shape[0]
#     overlap = np.trace(np.conjugate(U_tgt.T) @ U_pred)
#     F_process = (np.abs(overlap) ** 2) / (d ** 2)  # process fidelity
#     return float((d * F_process + 1) / (d + 1))    # average gate fidelity

# def frobenius_norm_phase_invariant(U_pred: np.ndarray, U_tgt: np.ndarray, normalize: bool = True) -> float:
#     """
#     Compute Frobenius distance between two unitaries, invariant to global phase.
#     Args:
#         U_pred: predicted unitary (d x d matrix)
#         U_tgt: target unitary (d x d matrix)
#         normalize: if True, divide by sqrt(d) so values lie in [0, 2]
#     """
#     d = U_pred.shape[0]
#     overlap = np.trace(np.conjugate(U_tgt.T) @ U_pred)  # Tr(V†U)
#     # Min Frobenius distance squared after optimal phase alignment
#     val_sq = max(0.0, 2.0 * d - 2.0 * np.abs(overlap))
#     val = math.sqrt(val_sq)
#     if normalize:
#         val /= math.sqrt(d)  # keep in [0, 2]
#     return float(val)

# def frobenius_norm(U_pred: np.ndarray, U_tgt: np.ndarray, normalize: bool = False) -> float:
#     """
#     Frobenius distance between two unitaries: ||U_pred - U_tgt||_F.
#     If normalize=True, returns ||U_pred - U_tgt||_F / sqrt(dim).
#     """
#     assert U_pred.shape == U_tgt.shape, "Unitary shapes must match"
#     diff = U_pred - U_tgt
#     val = np.linalg.norm(diff, 'fro')
#     if normalize:
#         d = U_pred.shape[0]
#         val = val / math.sqrt(d)
#     return float(np.real(val))
# # =========================================================
# # Penalty for predicting Identity ('I'=0) on real rows
# # =========================================================
# ID_SIGMA   = 0.45   # how sharply to detect "near 0"
# ID_LAMBDA  = 0.15   # weight of the identity penalty (tune as needed)

# def identity_soft_mask(gtype_raw: torch.Tensor, sigma: float = ID_SIGMA) -> torch.Tensor:
#     """Smooth indicator (0..1) that gate_type is near Identity (0). Accepts [...]-shaped tensors."""
#     return torch.clamp(torch.exp(-0.5 * ((gtype_raw - 0.0) / sigma) ** 2), 0.0, 1.0)


# # =========================================================
# # Dataset (ALWAYS stores labels with length MAX_GATES * 4)
# # =========================================================
# class UnitaryDataset(Dataset):
#     """
#     data   : flat real+imag unitary (float32 CPU) of length d_state
#     labels : flattened circuit vector [MAX_GATES*4] (float32 CPU)
#     """
#     def __init__(self, num_qubits, d_state, data_dir, train_gates,
#                  existing_data=None, existing_labels=None,
#                  new_samples=0):
#         self.num_qubits = num_qubits
#         self.train_gates = int(train_gates)
#         self.d_state    = d_state
#         self.data_dir   = data_dir

#         ensure_dir(self.data_dir)
#         data_list, label_list = [], []

#         # Load mean/std if present
#         self.mean = None
#         self.std  = None
#         meta_path = os.path.join(self.data_dir, "meta.json")
#         if os.path.exists(meta_path):
#             with open(meta_path, "r") as f:
#                 meta = json.load(f)
#             if int(meta.get("d_state", 0)) == d_state and int(meta.get("max_gates", 0)) == MAX_GATES:
#                 self.mean = torch.tensor(meta["mean"], dtype=torch.float32)
#                 self.std  = torch.tensor(meta["std"],  dtype=torch.float32)

#         # Bring in existing
#         if existing_data is not None and existing_labels is not None:
#             fixed_data  = []
#             fixed_label = []
#             for d, l in zip(existing_data, existing_labels):
#                 d = self._fix_data_size(torch.tensor(d), d_state)
#                 l = self._fix_label_size(torch.tensor(l), MAX_GATES * 4)
#                 fixed_data.append(d)
#                 fixed_label.append(l)
#             data_list.extend(fixed_data)
#             label_list.extend(fixed_label)

#         # Uniqueness set AFTER fixing size
#         label_keys = {self._label_key(t) for t in label_list}

#         # Add new unique samples
#         added = 0
#         tries = 0
#         while added < int(new_samples):
#             tries += 1

#             # -------- choose number of gates for this sample (fixed vs mixed) --------
#             if USE_MIXED_LENGTHS:
#                 # Random L in [MIN_GEN_GATES, MAX_GATES]
#                 L = int(np.random.randint(MIN_GEN_GATES, MAX_GATES + 1))
#             else:
#                 # Fixed L = train_gates
#                 L = int(self.train_gates)

#             qc, rows = create_random_circuit_fixed_len(self.num_qubits, L)
#             U = reverse_qubit_order(Operator(qc).data)
#             unitary = torch.cat([
#                 torch.tensor(U.real, dtype=torch.float32).flatten(),
#                 torch.tensor(U.imag, dtype=torch.float32).flatten()
#             ])
#             unitary = self._fix_data_size(unitary, d_state)
#             rows_padded = pad_rows_to_max_gates(rows, MAX_GATES)
#             label = rows_padded.flatten()
#             key = self._label_key(label)
#             if key in label_keys:
#                 continue
#             label_keys.add(key)
#             data_list.append(unitary)
#             label_list.append(label)
#             added += 1

#         if len(data_list) == 0:
#             # Fallback single sample
#             L = max(1, self.train_gates) if not USE_MIXED_LENGTHS else max(1, MIN_GEN_GATES)
#             qc, rows = create_random_circuit_fixed_len(self.num_qubits, L)
#             U = reverse_qubit_order(Operator(qc).data)
#             unitary = torch.cat([
#                 torch.tensor(U.real, dtype=torch.float32).flatten(),
#                 torch.tensor(U.imag, dtype=torch.float32).flatten()
#             ])
#             unitary = self._fix_data_size(unitary, d_state)
#             rows_padded = pad_rows_to_max_gates(rows, MAX_GATES)
#             label = rows_padded.flatten()
#             data_list.append(unitary)
#             label_list.append(label)

#         self.data   = torch.stack(data_list,  dim=0).contiguous()
#         self.labels = torch.stack(label_list, dim=0).contiguous()

#         # Compute dataset mean/std if missing
#         if self.mean is None or self.std is None:
#             mean = self.data.mean(dim=0)
#             var  = self.data.var(dim=0, unbiased=False)
#             std  = torch.sqrt(var + 1e-6)
#             self.mean = mean
#             self.std  = torch.clamp(std, min=1e-3)
#             with open(meta_path, "w") as f:
#                 json.dump({
#                     "mean": self.mean.tolist(),
#                     "std":  self.std.tolist(),
#                     "d_state": d_state,
#                     "max_gates": MAX_GATES
#                 }, f)

#         print(f"[DATA] Unique added: {added}/{tries} (tries≈{tries})")
#         print(f"[DATA] Final dataset size: {len(self.data)} samples")
#         print(f"[DATA] Data tensor shape:   {tuple(self.data.shape)}")
#         print(f"[DATA] Labels tensor shape: {tuple(self.labels.shape)} (expected second dim {MAX_GATES*4})")

#     @staticmethod
#     def _label_key(t: torch.Tensor) -> bytes:
#         return t.detach().cpu().to(torch.float32).numpy().tobytes()

#     @staticmethod
#     def _fix_label_size(t: torch.Tensor, expected_len: int) -> torch.Tensor:
#         t = t.flatten().to(torch.float32)
#         cur = t.numel()
#         if cur == expected_len: return t
#         if cur > expected_len:  return t[:expected_len]
#         missing = expected_len - cur
#         n_slots = (missing + 3)//4
#         pad_gate = torch.tensor([0.0, 0.0, 0.0, -1.0], dtype=torch.float32)
#         pad = pad_gate.repeat(n_slots)[:missing]
#         return torch.cat([t, pad], dim=0)

#     @staticmethod
#     def _fix_data_size(t: torch.Tensor, expected_len: int) -> torch.Tensor:
#         t = t.flatten().to(torch.float32)
#         cur = t.numel()
#         if cur == expected_len: return t
#         if cur > expected_len:  return t[:expected_len]
#         return torch.cat([t, torch.zeros(expected_len - cur, dtype=torch.float32)], dim=0)

#     def __len__(self): return self.data.size(0)

#     def __getitem__(self, idx):
#         x = self.data[idx]
#         x = (x - self.mean) / (self.std + 1e-6)
#         x = torch.nan_to_num(x, nan=0.0, posinf=1e4, neginf=-1e4)
#         y = self.labels[idx]
#         y = torch.nan_to_num(y, nan=0.0, posinf=1e4, neginf=-1e4)
#         return x, y

# # =========================================================
# # Model
# # =========================================================
# class ResidualFFN(nn.Module):
#     def __init__(self, d_model, mult=4, p_drop=0.3):
#         super().__init__()
#         self.norm = nn.LayerNorm(d_model)
#         self.ffn  = nn.Sequential(
#             nn.Linear(d_model, d_model*mult),
#             nn.GELU(),
#             nn.Dropout(p_drop),
#             nn.Linear(d_model*mult, d_model),
#             nn.Dropout(p_drop),
#         )
#     def forward(self, x):
#         return x + self.ffn(self.norm(x))

# class QuantumCircuitModel(nn.Module):
#     def __init__(self, d_state, train_gates,
#                  mamba_d_model=1024, mamba_d_state=128,
#                  d_conv=4, expand=2, p_drop=0.1
#                  ):
#         super().__init__()
#         self.num_gates = train_gates
#         self.out_per_gate = 4
#         self.d_model = mamba_d_model

#         self.in_norm = nn.LayerNorm(d_state)
#         self.fc_in   = nn.Linear(d_state, self.num_gates * mamba_d_model)

#         self.mamba   = Mamba(d_model=mamba_d_model, d_state=mamba_d_state,
#                              d_conv=d_conv, expand=expand)
#         self.post_mb_norm = nn.LayerNorm(mamba_d_model)
#         self.block = ResidualFFN(mamba_d_model, mult=4, p_drop=p_drop)

#         self.fc_out = nn.Linear(mamba_d_model, self.out_per_gate)

#         nn.init.xavier_uniform_(self.fc_in.weight);  nn.init.zeros_(self.fc_in.bias)
#         nn.init.xavier_uniform_(self.fc_out.weight); nn.init.zeros_(self.fc_out.bias)

#         # one-shot debug toggle
#         self._printed_once = False

#     def _maybe_print(self, msg):
#         if DEBUG_EVERY_FORWARD or not self._printed_once:
#             print(msg)

#     def forward(self, x):  # x: [B, d_state]
#         B = x.size(0)
#         self._maybe_print(f"[MODEL] input: {tuple(x.shape)}")

#         x = self.in_norm(x)
#         self._maybe_print(f"[MODEL] after in_norm: {tuple(x.shape)}")

#         x = self.fc_in(x)
#         self._maybe_print(f"[MODEL] after fc_in: {tuple(x.shape)}  (expect [B, {self.num_gates*self.d_model}])")

#         x = x.view(B, self.num_gates, self.d_model)
#         self._maybe_print(f"[MODEL] after view -> seq: {tuple(x.shape)}  (L={self.num_gates}, D={self.d_model})")

#         x = self.mamba(x)
#         self._maybe_print(f"[MODEL] after Mamba: {tuple(x.shape)}")

#         x = self.post_mb_norm(x)
#         self._maybe_print(f"[MODEL] after post_mb_norm: {tuple(x.shape)}")

#         x = self.block(x)
#         self._maybe_print(f"[MODEL] after ResidualFFN: {tuple(x.shape)}")

#         raw = self.fc_out(x)  # [B,L,4]
#         self._maybe_print(f"[MODEL] after fc_out (raw): {tuple(raw.shape)}")

#         angle = torch.tanh(raw[..., 2])
#         gate_type = raw[..., 0]
#         qubit     = raw[..., 1]
#         target    = raw[..., 3]
#         out = torch.stack([gate_type, qubit, angle, target], dim=-1)
#         self._maybe_print(f"[MODEL] stacked out: {tuple(out.shape)}")

#         out = out.reshape(B, self.num_gates * 4)
#         self._maybe_print(f"[MODEL] final flat: {tuple(out.shape)} ; fourL={out.size(1)} L={out.size(1)//4}")

#         self._printed_once = True
#         return out

# # =========================================================
# # Warmup + Cosine LR
# # =========================================================
# class WarmupCosine:
#     def __init__(self, optimizer, warmup_epochs, total_epochs, base_lr):
#         self.opt = optimizer
#         self.warm = max(1, warmup_epochs)
#         self.total = max(self.warm+1, total_epochs)
#         self.base = base_lr
#     def step(self, epoch):
#         if epoch < self.warm:
#             lr = self.base * float(epoch + 1) / float(self.warm)
#         else:
#             t = (epoch - self.warm) / max(1, (self.total - self.warm))
#             lr = 0.5 * self.base * (1 + math.cos(math.pi * t))
#         for pg in self.opt.param_groups:
#             pg["lr"] = lr

# # =========================================================
# # Main
# # =========================================================
# if __name__ == "__main__":
#     seed_everything(SEED)

#     # ----------------- Config -----------------
#     num_qubits  = 4

#     # ---- Circuit generation settings ----
#     USE_MIXED_LENGTHS = True      # True: random lengths in [MIN_GEN_GATES, MAX_GATES]; False: fixed length
#     MIN_GEN_GATES     = 5         # used only when USE_MIXED_LENGTHS = True
#     # MAX_GATES already defined above

#     # Model always predicts MAX_GATES rows (masking ignores pads or extra rows)
#     TRAIN_GATES = MAX_GATES
#     AUTO_ALIGN_LENGTH_FILTER = False    # automatically keep all L in [MIN_GEN_GATES..MAX_GATES]
#     FIXED_TRAIN_LENGTH = 10  # <-- set this to the specific L you want when fixed mode is used


#     d_state     = 2 ** num_qubits * 2 ** num_qubits * 2
#     batch_size  = 128
#     num_epochs  = 60

#     base_lr   = 1e-4
#     warmup_ep = 3
#     grad_clip = 0.5

#     # # ---- Length filtering policy (auto-aligned with your choice) ----
#     # AUTO_ALIGN_LENGTH_FILTER = True  # True => ALLOWED_LENGTHS auto-matches mode; False => use MANUAL_ALLOWED_LENGTHS
#     # MANUAL_ALLOWED_LENGTHS   = None  # e.g., {6,8,10} if AUTO_ALIGN_LENGTH_FILTER = False

#     # if AUTO_ALIGN_LENGTH_FILTER:
#     #     if USE_MIXED_LENGTHS:
#     #         ALLOWED_LENGTHS = set(range(MIN_GEN_GATES, MAX_GATES + 1))
#     #     else:
#     #         # fixed-length mode => keep only that length
#     #         ALLOWED_LENGTHS = {int(TRAIN_GATES)} if TRAIN_GATES <= MAX_GATES else {MAX_GATES}
#     #     print(f"[LENGTH FILTER] AUTO mode -> ALLOWED_LENGTHS = {sorted(ALLOWED_LENGTHS)[:5]}"
#     #           f"{'...' if len(ALLOWED_LENGTHS) > 5 else ''}")
#     # else:
#     #     ALLOWED_LENGTHS = MANUAL_ALLOWED_LENGTHS
#     #     print(f"[LENGTH FILTER] MANUAL mode -> ALLOWED_LENGTHS = {ALLOWED_LENGTHS}")

#     # ---- Length filtering policy (auto-aligned with your choice) ----
#     MANUAL_ALLOWED_LENGTHS   = None  # e.g., {6,8,10} if AUTO_ALIGN_LENGTH_FILTER = False
#     gen_len_for_fixed_mode = FIXED_TRAIN_LENGTH

#     # if AUTO_ALIGN_LENGTH_FILTER:
#     #     if USE_MIXED_LENGTHS:
#     #         ALLOWED_LENGTHS = set(range(MIN_GEN_GATES, MAX_GATES + 1))
#     #     else:
#     #         # fixed-length mode => keep only the generator's fixed length
#     #         ALLOWED_LENGTHS = {int(gen_len_for_fixed_mode)}
#     #     print(f"[LENGTH FILTER] AUTO mode -> ALLOWED_LENGTHS = {sorted(ALLOWED_LENGTHS)}")
#     # else:
#     #     ALLOWED_LENGTHS = MANUAL_ALLOWED_LENGTHS
#     #     print(f"[LENGTH FILTER] MANUAL mode -> ALLOWED_LENGTHS = {ALLOWED_LENGTHS}")


#     DETERMINISTIC_ORDER  = False

#     dataset_dir = f"dataset_quantum_circuits/{num_qubits}q"
#     ckpt_dir    = f"Checkpoints_quantum_circuits/{num_qubits}q_{TRAIN_GATES}g_mamba"
#     img_dir     = f"quantum_circuit_img/{num_qubits}q_{TRAIN_GATES}g"
#     plots_dir   = f"plots_quantum_circuits/{num_qubits}q_{TRAIN_GATES}g"

#     ensure_dir(dataset_dir)
#     ensure_dir(ckpt_dir)
#     ensure_dir(img_dir)
#     ensure_dir(plots_dir)
# # --------------- Dataset grow/resume ---------------
#     dataset_file = os.path.join(dataset_dir, f"dataset_max{MAX_GATES}g.pt")

#     # Choose the L used by the generator when NOT mixed:

#     if os.path.exists(dataset_file):
#         saved = torch.load(dataset_file, map_location="cpu")
#         existing_data   = list(saved.get("data", []))
#         existing_labels = list(saved.get("labels", []))
#         print(f"[DATA] Loaded existing dataset: {len(existing_data)} samples")
#         dataset = UnitaryDataset(
#             num_qubits, d_state, data_dir=dataset_dir,
#             # IMPORTANT:
#             train_gates = (MAX_GATES if USE_MIXED_LENGTHS else gen_len_for_fixed_mode),
#             existing_data=existing_data,
#             existing_labels=existing_labels,
#             new_samples=NEW_SAMPLES_PER_RUN
#         )
#     else:
#         dataset = UnitaryDataset(
#             num_qubits, d_state, data_dir=dataset_dir,
#             # IMPORTANT:
#             train_gates = (MAX_GATES if USE_MIXED_LENGTHS else gen_len_for_fixed_mode),
#             existing_data=None, existing_labels=None,
#             new_samples=NEW_SAMPLES_PER_RUN
#         )


#     # # --------------- Dataset grow/resume ---------------
#     # dataset_file = os.path.join(dataset_dir, f"dataset_max{MAX_GATES}g.pt")
#     # if os.path.exists(dataset_file):
#     #     saved = torch.load(dataset_file, map_location="cpu")
#     #     existing_data   = list(saved.get("data", []))
#     #     existing_labels = list(saved.get("labels", []))
#     #     print(f"[DATA] Loaded existing dataset: {len(existing_data)} samples")
#     #     dataset = UnitaryDataset(
#     #         num_qubits, d_state, data_dir=dataset_dir,
#     #         train_gates=MAX_GATES,
#     #         existing_data=existing_data,
#     #         existing_labels=existing_labels,
#     #         new_samples=NEW_SAMPLES_PER_RUN
#     #     )
#     # else:
#     #     dataset = UnitaryDataset(
#     #         num_qubits, d_state, data_dir=dataset_dir, train_gates=MAX_GATES,
#     #         existing_data=None, existing_labels=None,
#     #         new_samples=NEW_SAMPLES_PER_RUN
#     #     )

#     # ---- Optional length filter (AUTO or MANUAL) ----
#     # if ALLOWED_LENGTHS is not None:
#     #     keep = []
#     #     for i in range(len(dataset)):
#     #         label = dataset.labels[i]
#     #         L = 0
#     #         rows = label.view(MAX_GATES, 4)
#     #         for j in range(MAX_GATES):
#     #             if is_padded_row(rows[j]): break
#     #             L += 1
#     #         if L in ALLOWED_LENGTHS:
#     #             keep.append(i)
#     #     print(f"[FILTER] Keeping {len(keep)} / {len(dataset)} samples with lengths in {ALLOWED_LENGTHS}")
#     #     dataset = Subset(dataset, keep)
#     # else:
#     #     print("[FILTER] No length filtering applied (ALLOWED_LENGTHS=None).")

#     # save full dataset if not using a Subset
#     ensure_parent_dir(dataset_file)
#     if not isinstance(dataset, Subset):
#         torch.save({"data": dataset.data, "labels": dataset.labels}, dataset_file)
#         print(f"[DATA] Saved dataset & meta to {dataset_file}")
#     else:
#         print("[DATA] Using a filtered Subset in RAM; original dataset file left untouched.")

#     # # --------------- Splits / Loaders -------------------
#     # n_total = len(dataset)
#     # train_size = int(0.64 * n_total)
#     # val_size   = int(0.16 * n_total)
#     # test_size  = n_total - train_size - val_size
#     # full_train_ds, val_base_ds, test_ds = random_split(dataset, [train_size, val_size, test_size])
#     # print(f"[SPLIT] Train/Val/Test sizes: {len(full_train_ds)}/{len(val_base_ds)}/{len(test_ds)}")
# # --------------- Splits / Loaders -------------------
#     # n_total = len(dataset)
#     # train_size = int(0.9 * n_total)
#     # val_size   = int(0.05 * n_total)
#     # test_size  = n_total - train_size - val_size
#     # full_train_ds, val_base_ds, test_ds = random_split(dataset, [train_size, val_size, test_size])
#     # print(f"[SPLIT] Train/Val/Test sizes: {len(full_train_ds)}/{len(val_base_ds)}/{len(test_ds)}")

#     # # Always use the full training split (no train subset)
#     # train_epoch_ds = full_train_ds


#     # --------------- Splits / Loaders (frozen, reproducible) -------------------
#     split_file = os.path.join(dataset_dir, f"split_{SEED}.pt")
#     n_total = len(dataset)
#     train_size = int(0.90 * n_total)
#     val_size   = int(0.05 * n_total)
#     test_size  = n_total - train_size - val_size

#     if os.path.exists(split_file):
#         idx = torch.load(split_file)
#         train_idx, val_idx, test_idx = idx["train"], idx["val"], idx["test"]
#     else:
#         g = torch.Generator().manual_seed(SEED)
#         full_train_ds, val_base_ds, test_ds = random_split(dataset, [train_size, val_size, test_size], generator=g)
#         train_idx, val_idx, test_idx = full_train_ds.indices, val_base_ds.indices, test_ds.indices
#         torch.save({"train": train_idx, "val": val_idx, "test": test_idx}, split_file)

#     from torch.utils.data import Subset
#     train_ds = Subset(dataset, train_idx)
#     val_ds   = Subset(dataset, val_idx)
#     test_ds  = Subset(dataset, test_idx)
#     print(f"[SPLIT] Train/Val/Test sizes: {len(train_ds)}/{len(val_ds)}/{len(test_ds)}")

#     # ---- Compute normalization stats on TRAIN ONLY and freeze them
#     train_data = dataset.data[train_idx]  # raw stored tensors
#     mean = train_data.mean(dim=0)
#     std  = (train_data.var(dim=0, unbiased=False) + 1e-6).sqrt().clamp_min(1e-3)
#     dataset.mean = mean
#     dataset.std  = std

#     # Use full train split every epoch
#     train_epoch_ds = train_ds

#     # if USE_TRAIN_SUBSET:
#     #     n_total = len(full_train_ds)
#     #     n_take = min(NUM_TRAIN_SAMPLES, n_total)
#     #     rng = np.random.default_rng(SEED)
#     #     indices = rng.choice(n_total, size=n_take, replace=False)
#     #     train_epoch_ds = Subset(full_train_ds, indices)
#     #     print(f"[SPLIT] Using subset of train: {len(train_epoch_ds)}")
#     # else:
#     #     train_epoch_ds = full_train_ds

#     loader_kw = dict(batch_size=batch_size,
#                      num_workers=8,
#                      pin_memory=True,
#                      persistent_workers=True,
#                      drop_last=False)

#     # if DETERMINISTIC_ORDER:
#     #     g = torch.Generator()
#     #     g.manual_seed(SEED)
#     #     train_loader = DataLoader(train_epoch_ds, shuffle=False, generator=g, **loader_kw)
#     # else:
#     #     train_loader = DataLoader(train_epoch_ds, shuffle=True, **loader_kw)

#     # val_loader = DataLoader(val_base_ds, shuffle=False, **loader_kw)

#     if DETERMINISTIC_ORDER:
#         g = torch.Generator().manual_seed(SEED)
#         train_loader = DataLoader(train_epoch_ds, shuffle=False, generator=g, **loader_kw)
#     else:
#         train_loader = DataLoader(train_epoch_ds, shuffle=True, **loader_kw)

#     val_loader = DataLoader(val_ds, shuffle=False, **loader_kw)

#     # --------------- Model / Optim ----------------------
#     # model = QuantumCircuitModel(
#     #     d_state=d_state,
#     #     train_gates=MAX_GATES,
#     #     mamba_d_model=1024, mamba_d_state=128,
#     #     d_conv=4, expand=2, p_drop=0.2,
#     # ).to(device)

#     model = QuantumCircuitModel(
#         d_state=d_state,
#         train_gates=MAX_GATES,
#         mamba_d_model=1024,   # smaller than 1024 to cut capacity
#         mamba_d_state=128,
#         d_conv=4, expand=2,
#         p_drop=0.3          # more dropout
#     ).to(device)

#     # print model output width once
#     with torch.no_grad():
#         dummy_out = model(torch.zeros(1, d_state, device=device))
#         fourL = dummy_out.size(1)
#         print(f"[MODEL] Output width (fourL): {fourL} -> L={fourL//4}")

#     optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, betas=(0.9, 0.95), weight_decay=0.3)
#     mse = nn.MSELoss(reduction="none")
#     scheduler = WarmupCosine(optimizer, warmup_epochs=warmup_ep, total_epochs=num_epochs, base_lr=base_lr)
#     scaler = GradScaler('cuda')
#     # ---- Initialize tracking state before resume ----
#     train_losses = []
#     val_losses   = []
#     best_val     = float("inf")
#     best_epoch   = -1
#     start_epoch  = 0

#     # For Frobenius reporting (already present)
#     best_frob_norm  = None
#     best_frob_epoch = None

#     # NEW: For Fidelity reporting
#     best_fidelity = float('-inf')
#     best_fidelity_epoch = None



#     # # --------------- Resume (if exists) -----------------
#     # last_ckpt_path    = os.path.join(ckpt_dir, "last_checkpoint.pt")
#     # best_weights_path = os.path.join(ckpt_dir, "model_best.pt")

#     # train_losses, val_losses = [], []
#     # best_val = float("inf")
#     # best_epoch = -1
#     # start_epoch = 0

#     # # Track best-of-run Frobenius norm
#     # best_frob_norm = None
#     # best_frob_epoch = None

#     # if os.path.exists(last_ckpt_path):
#     #     ck = torch.load(last_ckpt_path, map_location="cpu")
#     #     try:
#     #         model.load_state_dict(ck["model_state_dict"], strict=True)
#     #         optimizer.load_state_dict(ck["optimizer_state_dict"])
#     #         if "scaler_state_dict" in ck:
#     #             scaler.load_state_dict(ck["scaler_state_dict"])
#     #         train_losses = ck.get("train_losses", [])
#     #         val_losses   = ck.get("val_losses", [])
#     #         best_val     = ck.get("best_val_loss", float("inf"))
#     #         best_epoch   = ck.get("best_epoch", -1)
#     #         start_epoch  = ck.get("epoch", 0) + 1
#     #         for pg in optimizer.param_groups:
#     #             pg['lr'] = min(pg['lr'], 1e-4)
#     #         print(f"[CKPT] Resumed from epoch {start_epoch}, best={best_val:.6f} (ep {best_epoch})")
#     #     except Exception as e:
#     #         print(f"[CKPT] Could not strictly load old checkpoint, starting fresh. Reason: {e}")

#     # print("[CKPT] Resuming training run.")
#     last_ckpt_path     = os.path.join(ckpt_dir, "last_checkpoint.pt")
#     best_ckpt_path     = os.path.join(ckpt_dir, "best_checkpoint.pt")
#     best_weights_path  = os.path.join(ckpt_dir, "model_best.pt")  # keep for images

#     resume_path = best_ckpt_path if os.path.exists(best_ckpt_path) else (
#                 last_ckpt_path if os.path.exists(last_ckpt_path) else None)

#     if resume_path is not None:
#         ck = torch.load(resume_path, map_location="cpu")
#         try:
#             model.load_state_dict(ck["model_state_dict"], strict=True)
#             optimizer.load_state_dict(ck["optimizer_state_dict"])
#             if "scaler_state_dict" in ck:
#                 scaler.load_state_dict(ck["scaler_state_dict"])
#             train_losses = ck.get("train_losses", [])
#             val_losses   = ck.get("val_losses", [])
#             best_val     = ck.get("best_val_loss", float("inf"))
#             best_epoch   = ck.get("best_epoch", -1)
#             best_fidelity       = ck.get("best_fidelity", float("-inf"))
#             best_fidelity_epoch = ck.get("best_fidelity_epoch", None)
#             best_frob_norm      = ck.get("best_frob_norm", None)
#             best_frob_epoch     = ck.get("best_frob_epoch", None)

#             # continue training from the epoch after the best one
#             start_epoch  = int(best_epoch) + 1 if best_epoch is not None and best_epoch >= 0 else ck.get("epoch", 0) + 1

#             # optional safety cap on LR if you want to keep it
#             for pg in optimizer.param_groups:
#                 pg["lr"] = min(pg["lr"], 1e-4)

#             print(f"[CKPT] Resuming from {os.path.basename(resume_path)} at best epoch {best_epoch} -> start at {start_epoch}")
#         except Exception as e:
#             print(f"[CKPT] Could not strictly load checkpoint, starting fresh. Reason: {e}")
#     else:
#         print("[CKPT] No checkpoint found. Starting fresh.")


#     # Take a random dataset sample
#     qc, rows = create_random_circuit_fixed_len(num_qubits=5, exact_gates=10)
#     U_dataset = reverse_qubit_order(Operator(qc).data)

#     # Rebuild from saved rows
#     rows_padded = pad_rows_to_max_gates(rows, MAX_GATES)
#     qc_rebuilt = vector_to_circuit(rows_padded, num_qubits=5)
#     U_rebuilt = circuit_to_unitary(qc_rebuilt, reverse=True)

#     # Check difference
#     frob = frobenius_norm_phase_invariant(U_dataset, U_rebuilt, normalize=True)
#     print("Frobenius norm between original and rebuilt:", frob)
#     fidelity = avg_gate_fidelity(U_dataset, U_rebuilt)
#     print(f"[VAL] Frobenius={frob:.4f}, Fidelity={fidelity:.4f}")


#     # --------------- Training loop ---------------------
#     rising_patience   = 8
#     no_improve_pat    = 16
#     rising_count      = 0
#     no_improve_count  = 0

#     printed_train_shapes = False
#     printed_val_shapes   = False

#     for epoch in range(start_epoch, num_epochs):
#         epoch_start = time.time()
#         scheduler.step(epoch)

#         model.train()
#         running = 0.0
#         for unitary_inputs, target_circuits in train_loader:
#             unitary_inputs  = unitary_inputs.to(device, non_blocking=False)
#             target_circuits = target_circuits.to(device, non_blocking=False)  # [B, fourL]

#             assert target_circuits.size(1) % 4 == 0, "Labels width must be divisible by 4"

#             unitary_inputs  = torch.nan_to_num(unitary_inputs, nan=0.0, posinf=1e4, neginf=-1e4)
#             target_circuits = torch.nan_to_num(target_circuits, nan=0.0, posinf=1e4, neginf=-1e4)

#             # ---- build mask from the batch itself ----
#             B, fourL = target_circuits.shape
#             L = fourL // 4
#             rows = target_circuits.view(B, L, 4).contiguous()
#             is_pad_row = (
#                 (rows[...,0].round() == 0) &
#                 (rows[...,1].abs() < 1e-6) &
#                 (rows[...,2].abs() < 1e-6) &
#                 (rows[...,3].round() == -1)
#             )
#             mask_rows = (~is_pad_row).float()                              # [B, L]
#             mask_full = mask_rows.unsqueeze(-1).expand(-1, -1, 4).reshape(B, fourL)  # [B, fourL]
#             denom = mask_full.sum().clamp_min(1.0)

#             if not printed_train_shapes:
#                 print(f"[TRAIN] B={B}, fourL={fourL}, L={L}")
#                 print(f"[TRAIN] mask_rows:{tuple(mask_rows.shape)}, mask_full:{tuple(mask_full.shape)}")
#                 printed_train_shapes = True

#             optimizer.zero_grad(set_to_none=True)

#             if AMP_DTYPE is not None:
#                 with autocast(device_type='cuda', dtype=AMP_DTYPE):
#                     outputs = model(unitary_inputs)  # [B, fourL]
#                     outputs = torch.nan_to_num(outputs, nan=0.0, posinf=1e6, neginf=-1e6)
#                     targets = target_circuits
#                     per_el = mse(outputs, targets)
#                     masked_mse = (per_el * mask_full).sum() / denom

#                     out_seq = outputs.view(B, L, 4)
#                     gtype_pred = out_seq[..., 0]
#                     qubit_pred = out_seq[..., 1]
#                     targt_pred = out_seq[..., 3]
#                     mask2q  = two_qubit_soft_mask(gtype_pred) * mask_rows
#                     hinge   = same_qubit_hinge(qubit_pred, targt_pred)
#                     penalty = (mask2q * hinge).sum() / mask2q.sum().clamp_min(1.0)


#                     # Identity penalty (discourage predicting I on real rows)
#                     id_mask = identity_soft_mask(gtype_pred)              # same shape as gtype_pred: [B, L]
#                     id_penalty = (id_mask * mask_rows).sum() / mask_rows.sum().clamp_min(1.0)

#                     # Total loss
#                     loss = masked_mse + TWOQ_LAMBDA * penalty + ID_LAMBDA * id_penalty
#             else:
#                 outputs = model(unitary_inputs)
#                 outputs = torch.nan_to_num(outputs, nan=0.0, posinf=1e6, neginf=-1e6)
#                 targets = target_circuits
#                 per_el = mse(outputs, targets)
#                 masked_mse = (per_el * mask_full).sum() / denom

#                 out_seq    = outputs.view(B, L, 4)
#                 gtype_pred = out_seq[..., 0]
#                 qubit_pred = out_seq[..., 1]
#                 targt_pred = out_seq[..., 3]

#                 # existing two-qubit penalty
#                 mask2q  = two_qubit_soft_mask(gtype_pred) * mask_rows
#                 hinge   = same_qubit_hinge(qubit_pred, targt_pred)
#                 penalty = (mask2q * hinge).sum() / mask2q.sum().clamp_min(1.0)

#                 # NEW: identity penalty (ignore padded rows via mask_rows)
#                 id_mask    = identity_soft_mask(gtype_pred)
#                 id_penalty = (id_mask * mask_rows).sum() / mask_rows.sum().clamp_min(1.0)

#                 loss = masked_mse + TWOQ_LAMBDA * penalty + ID_LAMBDA * id_penalty



#             if not torch.isfinite(loss):
#                 for pg in optimizer.param_groups:
#                     pg['lr'] = max(pg['lr'] * 0.5, 1e-6)
#                 print("[WARN] Non-finite loss encountered. Skipping batch. LR ->",
#                       optimizer.param_groups[0]['lr'])
#                 continue

#             scaler.scale(loss).backward()
#             scaler.unscale_(optimizer)
#             nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
#             scaler.step(optimizer)
#             scaler.update()
#             running += float(loss.detach().cpu())

#         train_loss = running / max(1, len(train_loader))

#         # --------- Validation ---------
#         model.eval()
#         v_running = 0.0
#         best_sample_pair = None
#         best_sample_loss = None

#         with torch.no_grad():
#             for unitary_inputs, target_circuits in val_loader:
#                 unitary_inputs  = unitary_inputs.to(device, non_blocking=False)
#                 target_circuits = target_circuits.to(device, non_blocking=False)

#                 assert target_circuits.size(1) % 4 == 0
#                 unitary_inputs  = torch.nan_to_num(unitary_inputs, nan=0.0, posinf=1e4, neginf=-1e4)
#                 target_circuits = torch.nan_to_num(target_circuits, nan=0.0, posinf=1e4, neginf=-1e4)

#                 B, fourL = target_circuits.shape
#                 L = fourL // 4
#                 rows = target_circuits.view(B, L, 4).contiguous()
#                 is_pad_row = (
#                     (rows[...,0].round() == 0) &
#                     (rows[...,1].abs() < 1e-6) &
#                     (rows[...,2].abs() < 1e-6) &
#                     (rows[...,3].round() == -1)
#                 )
#                 mask_rows = (~is_pad_row).float()
#                 mask_full = mask_rows.unsqueeze(-1).expand(-1, -1, 4).reshape(B, fourL)
#                 denom = mask_full.sum().clamp_min(1.0)

#                 if not printed_val_shapes:
#                     avg_rows = mask_rows.sum(dim=1).float().mean().item()
#                     print(f"[VAL] mean non-padded rows per sample: {avg_rows:.2f}")

#                     # print(f"[VAL]   B={B}, fourL={fourL}, L={L}")
#                     # print(f"[VAL]   mask_rows:{tuple(mask_rows.shape)}, mask_full:{tuple(mask_full.shape)}")
#                     printed_val_shapes = True

#                 if AMP_DTYPE is not None:
#                     with autocast(device_type='cuda', dtype=AMP_DTYPE):
#                         outputs = model(unitary_inputs)
#                         outputs = torch.nan_to_num(outputs, nan=0.0, posinf=1e6, neginf=-1e6)
#                         per_el = mse(outputs, target_circuits)
#                         masked_mse = (per_el * mask_full).sum() / denom
#                         out_seq   = outputs.view(B, L, 4)
#                         gtype_pred = out_seq[..., 0]
#                         qubit_pred = out_seq[..., 1]
#                         targt_pred = out_seq[..., 3]
#                         mask2q     = two_qubit_soft_mask(gtype_pred) * mask_rows
#                         hinge   = same_qubit_hinge(qubit_pred, targt_pred)
#                         penalty = (mask2q * hinge).sum() / mask2q.sum().clamp_min(1.0)
#                         id_mask    = identity_soft_mask(gtype_pred)
#                         id_penalty = (id_mask * mask_rows).sum() / mask_rows.sum().clamp_min(1.0)
#                         v_loss  = masked_mse + TWOQ_LAMBDA * penalty + ID_LAMBDA * id_penalty
#                 else:
#                     outputs = model(unitary_inputs)
#                     outputs = torch.nan_to_num(outputs, nan=0.0, posinf=1e6, neginf=-1e6)
#                     per_el = mse(outputs, target_circuits)
#                     masked_mse = (per_el * mask_full).sum() / denom
#                     out_seq   = outputs.view(B, L, 4)
#                     gtype_pred = out_seq[..., 0]
#                     qubit_pred = out_seq[..., 1]
#                     targt_pred = out_seq[..., 3]
#                     mask2q     = two_qubit_soft_mask(gtype_pred) * mask_rows
#                     hinge   = same_qubit_hinge(qubit_pred, targt_pred)
#                     penalty = (mask2q * hinge).sum() / mask2q.sum().clamp_min(1.0)
#                     id_mask    = identity_soft_mask(gtype_pred)
#                     id_penalty = (id_mask * mask_rows).sum() / mask_rows.sum().clamp_min(1.0)
#                     v_loss  = masked_mse + TWOQ_LAMBDA * penalty + ID_LAMBDA * id_penalty

#                 if not torch.isfinite(v_loss):
#                     continue

#                 v_running += float(v_loss.detach().cpu())

#                 # pick best sample by masked per-sample loss
#                 diff = (outputs - target_circuits).view(B, L, 4)
#                 per_row = diff.pow(2).mean(dim=-1) * mask_rows
#                 per_sample = per_row.sum(dim=1) / mask_rows.sum(dim=1).clamp_min(1.0)
#                 b_idx = torch.argmin(per_sample)
#                 b_best = per_sample[b_idx].item()
#                 if (best_sample_loss is None) or (b_best < best_sample_loss):
#                     best_sample_loss = b_best
#                     pred_vec_full = outputs[b_idx].detach().float().cpu().view(L, 4).numpy()
#                     tgt_vec_full  = target_circuits[b_idx].detach().float().cpu().view(L, 4).numpy()
#                     Ltrue = int(mask_rows[b_idx].sum().item())
#                     best_sample_pair = (pred_vec_full[:Ltrue], tgt_vec_full[:Ltrue])

#         val_loss = v_running / max(1, len(val_loader))
#         train_losses.append(train_loss)
#         val_losses.append(val_loss)

#         improved = val_loss < best_val - 1e-12
#         if improved:
#             best_val   = val_loss
#             best_epoch = epoch
#             rising_count = 0
#             no_improve_count = 0
#             ensure_parent_dir(best_weights_path)
#             torch.save(model.state_dict(), best_weights_path)
#             best_ckpt_path = os.path.join(ckpt_dir, "best_checkpoint.pt")
#             ensure_parent_dir(best_ckpt_path)
#             torch.save({
#                 "epoch": epoch,  # epoch index at which best was observed
#                 "model_state_dict": model.state_dict(),
#                 "optimizer_state_dict": optimizer.state_dict(),
#                 "scaler_state_dict": scaler.state_dict(),
#                 "best_val_loss": best_val,
#                 "best_epoch": epoch,  # record best explicitly
#                 "train_losses": train_losses,
#                 "val_losses": val_losses,
#                 "best_fidelity": best_fidelity,
#                 "best_fidelity_epoch": best_fidelity_epoch,
#                 "best_frob_norm": best_frob_norm,
#                 "best_frob_epoch": best_frob_epoch,
#                 "meta": {
#                     "num_qubits": num_qubits,
#                     "train_gates": TRAIN_GATES,
#                     "max_gates": MAX_GATES,
#                     "d_state": d_state,
#                     "timestamp": ts()
#                 }
#             }, best_ckpt_path)
#             if best_sample_pair is not None:
#                 pred_vec, tgt_vec = best_sample_pair
#                 qc_pred   = vector_to_circuit(pred_vec, num_qubits)
#                 qc_target = vector_to_circuit(tgt_vec, num_qubits)
#                 save_circuit_image(qc_target, os.path.join(img_dir, f"best_target_epoch{epoch+1}.png"))
#                 save_circuit_image(qc_pred,   os.path.join(img_dir, f"best_pred_epoch{epoch+1}.png"))

#                 # ---- Frobenius norm for best-of-run sample
#                 U_pred = circuit_to_unitary(qc_pred, reverse=True)
#                 U_tgt  = circuit_to_unitary(qc_target, reverse=True)
#                 this_frob = frobenius_norm_phase_invariant(U_pred, U_tgt, normalize=True)  # set True to get normalized value
#                 best_frob_norm  = this_frob
#                 best_frob_epoch = epoch + 1
#                 print(f"[METRIC] Frobenius norm (best-of-run so far) at epoch {best_frob_epoch}: {best_frob_norm:.6e}")


#         else:
#             no_improve_count += 1
#             if len(val_losses) >= 2 and val_losses[-1] > val_losses[-2] + 1e-12:
#                 rising_count += 1
#             else:
#                 rising_count = 0

#         save_loss_plot(train_losses, val_losses,
#                        os.path.join(plots_dir, f"loss_plot_{ts_tag()}.png"))

#         ensure_parent_dir(last_ckpt_path)
#         torch.save({
#             "epoch": epoch,
#             "model_state_dict": model.state_dict(),
#             "optimizer_state_dict": optimizer.state_dict(),
#             "scaler_state_dict": scaler.state_dict(),
#             "best_val_loss": best_val,
#             "best_epoch": best_epoch,
#             "train_losses": train_losses,
#             "val_losses": val_losses,
#             "meta": {
#                 "num_qubits": num_qubits,
#                 "train_gates": TRAIN_GATES,
#                 "max_gates": MAX_GATES,
#                 "d_state": d_state,
#                 "timestamp": ts()
#             }
#         }, last_ckpt_path)

#         # # ---- Frobenius norm for best sample of this epoch (not just best-of-run)
#         # if best_sample_pair is not None:
#         #     pred_vec, tgt_vec = best_sample_pair
#         #     qc_pred   = vector_to_circuit(pred_vec, num_qubits)
#         #     qc_target = vector_to_circuit(tgt_vec, num_qubits)
#         #     U_pred = circuit_to_unitary(qc_pred, reverse=True)
#         #     U_tgt  = circuit_to_unitary(qc_target, reverse=True)
#         #     this_frob = frobenius_norm_phase_invariant(U_pred, U_tgt, normalize=True)
#         #     print(f"[METRIC] Frobenius norm (epoch {epoch+1}): {this_frob:.6e}")
# # ---- Fidelity & Frobenius for the best sample of this epoch
#         if best_sample_pair is not None:
#             pred_vec, tgt_vec = best_sample_pair
#             qc_pred   = vector_to_circuit(pred_vec, num_qubits)
#             qc_target = vector_to_circuit(tgt_vec, num_qubits)
#             U_pred = circuit_to_unitary(qc_pred, reverse=True)
#             U_tgt  = circuit_to_unitary(qc_target, reverse=True)

#             # Per-epoch metrics
#             this_frob = frobenius_norm_phase_invariant(U_pred, U_tgt, normalize=True)
#             this_fid  = avg_gate_fidelity(U_pred, U_tgt)

#             # Update bests
#             if (best_frob_norm is None) or (this_frob < best_frob_norm):
#                 best_frob_norm  = this_frob
#                 best_frob_epoch = epoch + 1
#             if this_fid > best_fidelity:
#                 best_fidelity        = this_fid
#                 best_fidelity_epoch  = epoch + 1

#             # Pretty strings for best-so-far
#             bf   = "n/a" if best_fidelity_epoch is None else f"{best_fidelity:.6f} (ep {best_fidelity_epoch})"
#             bfro = "n/a" if best_frob_epoch     is None else f"{best_frob_norm:.6e} (ep {best_frob_epoch})"

#             # Print all 4 every epoch
#             print(f"[METRIC] Epoch {epoch+1}: "
#                 f"Fidelity={this_fid:.6f} | Best Fidelity={bf} | "
#                 f"Frobenius={this_frob:.6e} | Best Frobenius={bfro}")
#         else:
#             # If no best sample was identified this epoch, still echo best-so-far
#             bf   = "n/a" if best_fidelity_epoch is None else f"{best_fidelity:.6f} (ep {best_fidelity_epoch})"
#             bfro = "n/a" if best_frob_epoch     is None else f"{best_frob_norm:.6e} (ep {best_frob_epoch})"
#             print(f"[METRIC] Epoch {epoch+1}: Fidelity=n/a | Best Fidelity={bf} | Frobenius=n/a | Best Frobenius={bfro}")

#         elapsed = time.time() - epoch_start
#         print(f"[{ts()}] Epoch {epoch+1}/{num_epochs} | "
#               f"Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f} | "
#               f"Best: {best_val:.6f} (ep {best_epoch+1}) | "
#               f"rise:{rising_count}/{rising_patience} noimp:{no_improve_count}/{no_improve_pat} | "
#               f"Time: {elapsed:.2f}s")

#         if rising_count >= rising_patience or no_improve_count >= no_improve_pat:
#             print(f"[STOP] Early stopping (rising={rising_count}/{rising_patience}, "
#                   f"no_improve={no_improve_count}/{no_improve_pat}).")
#             break

#     # ---- Final Frobenius report
#     if best_frob_norm is not None:
#         print(f"[RESULT] Best-of-run Frobenius norm: {best_frob_norm:.6e} (epoch {best_frob_epoch})")
#     else:
#         print("[RESULT] No Frobenius norm computed (no validation improvement saved).")
#         # ---- Final Fidelity report
#     if best_fidelity_epoch is not None:
#         print(f"[RESULT] Best-of-run Fidelity: {best_fidelity:.6f} (epoch {best_fidelity_epoch})")
#     else:
#         print("[RESULT] No Fidelity computed.")


#     print("[DONE] Training complete.")



import os
import math
import time
import json
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import Dataset, DataLoader, random_split, Subset
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator
import matplotlib.pyplot as plt
from datetime import datetime

print("starting script")
print("starting script")
print("checking CUDA…", flush=True)
print("torch.cuda.is_available():", torch.cuda.is_available(), flush=True)
print("importing mamba_ssm…", flush=True)
from mamba_ssm import Mamba
print("imported mamba_ssm", flush=True)
import torch
print(torch.version.cuda, torch.cuda.get_device_name(0))
x = torch.tensor([1.0], device="cuda")
torch.cuda.synchronize()
print("CUDA ok")



# =========================================================
# GPU-ONLY
# =========================================================
if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU required. Enable GPU and try again.")
device = torch.device("cuda")

# =========================================================
# Mamba-SSM (pip install mamba-ssm)
# =========================================================
from mamba_ssm import Mamba

# =========================================================
# Mixed precision (kept OFF unless you set AMP_DTYPE)
# =========================================================
from torch.amp import GradScaler, autocast
AMP_DTYPE = torch.bfloat16  # set to torch.bfloat16 if you want AMP later

# =========================================================
# Debug controls
# =========================================================
DEBUG_EVERY_FORWARD = False  # set True to print shapes on every forward() call

# =========================================================
# Constants
# =========================================================
GATE_ENCODING = {
    "I": 0, "H": 1, "RX": 2, "RY": 3, "RZ": 4,
    "X": 5, "Y": 6, "Z": 7,
    "CX": 8, "CY": 9, "CZ": 10
}
GATE_DECODING = {v: k for k, v in GATE_ENCODING.items()}

MAX_QUBITS   = 5
MAX_GATES    = 30   # dataset labels stored as MAX_GATES*4
NEW_SAMPLES_PER_RUN = 250000

SEED = 1337
def seed_everything(seed: int = 1337):
    import random, numpy as np, torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# =========================================================
# Penalty for invalid two-qubit predictions (control == target)
# =========================================================
TWOQ_SIGMA   = 0.45
TWOQ_MARGIN  = 0.5
TWOQ_LAMBDA  = 0.25

# ---------------- Penalty helpers ----------------
def _gaussian_bump(x: torch.Tensor, center: float, sigma: float) -> torch.Tensor:
    return torch.exp(-0.5 * ((x - center) / sigma) ** 2)

def two_qubit_soft_mask(gtype_raw: torch.Tensor, sigma: float = TWOQ_SIGMA) -> torch.Tensor:
    m = (_gaussian_bump(gtype_raw, 8.0, sigma) +
         _gaussian_bump(gtype_raw, 9.0, sigma) +
         _gaussian_bump(gtype_raw, 10.0, sigma))
    return torch.clamp(m, 0.0, 1.0)

def same_qubit_hinge(qubit_raw: torch.Tensor, target_raw: torch.Tensor,
                     margin: float = TWOQ_MARGIN) -> torch.Tensor:
    return torch.relu(margin - torch.abs(qubit_raw - target_raw))

# =========================================================
# Helpers
# =========================================================
def ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def ts_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def ensure_parent_dir(filepath: str):
    parent = os.path.dirname(filepath)
    if parent:
        os.makedirs(parent, exist_ok=True)

def reverse_qubit_order(U):
    n = int(np.log2(U.shape[0]))
    def bit_reversed(i): return int(f"{i:0{n}b}"[::-1], 2)
    perm = [bit_reversed(i) for i in range(2**n)]
    return U[np.ix_(perm, perm)]

def normalize_angle(angle: float) -> float:
    a = float(angle)
    a = ((a + math.pi) % (2 * math.pi)) - math.pi
    return a / math.pi

def denormalize_angle(a_norm: float) -> float:
    return float(a_norm) * math.pi

def create_random_circuit_fixed_len(num_qubits: int, exact_gates: int):
    if num_qubits < 1:
        raise ValueError("num_qubits must be >= 1")
    qc = QuantumCircuit(num_qubits)
    rows = []
    oneq_gates = ["H", "RX", "RY", "RZ", "X", "Y", "Z"]
    twoq_gates = ["CX", "CY", "CZ"] if num_qubits >= 2 else []
    allowed_gates = oneq_gates + twoq_gates
    for _ in range(exact_gates):
        gate_name = np.random.choice(allowed_gates)
        qb = int(np.random.randint(0, num_qubits))
        angle = np.random.uniform(0, 2 * math.pi)
        tgt = -1
        if gate_name == "H":
            qc.h(qb); ang_norm = 0.0
        elif gate_name == "RX":
            qc.rx(angle, qb); ang_norm = normalize_angle(angle)
        elif gate_name == "RY":
            qc.ry(angle, qb); ang_norm = normalize_angle(angle)
        elif gate_name == "RZ":
            qc.rz(angle, qb); ang_norm = normalize_angle(angle)
        elif gate_name == "X":
            qc.x(qb); ang_norm = 0.0
        elif gate_name == "Y":
            qc.y(qb); ang_norm = 0.0
        elif gate_name == "Z":
            qc.z(qb); ang_norm = 0.0
        elif gate_name in ("CX", "CY", "CZ"):
            candidates = [q for q in range(num_qubits) if q != qb]
            if candidates:
                tgt = int(np.random.choice(candidates))
                if gate_name == "CX": qc.cx(qb, tgt)
                elif gate_name == "CY": qc.cy(qb, tgt)
                else: qc.cz(qb, tgt)
                ang_norm = 0.0
            else:
                gate_name = "H"; qc.h(qb); ang_norm = 0.0; tgt = -1
        else:
            gate_name = "H"; qc.h(qb); ang_norm = 0.0; tgt = -1
        rows.append([GATE_ENCODING[gate_name], qb, ang_norm, tgt])
    return qc, rows

def pad_rows_to_max_gates(rows, max_gates: int):
    r = torch.tensor(rows, dtype=torch.float32)
    G_old = r.shape[0]
    if G_old > max_gates:
        r = r[:max_gates]
    elif G_old < max_gates:
        pad_n = max_gates - G_old
        pad = torch.tensor([[GATE_ENCODING["I"], 0.0, 0.0, -1.0]] * pad_n, dtype=torch.float32)
        r = torch.cat([r, pad], dim=0)
    return r  # [max_gates, 4]

def is_padded_row(row):
    return (
        int(round(float(row[0]))) == GATE_ENCODING["I"] and
        abs(float(row[1])) < 1e-6 and
        abs(float(row[2])) < 1e-6 and
        int(round(float(row[3]))) == -1
    )

# =========================================================
# Vector -> Circuit (decoder)
# =========================================================
# def vector_to_circuit(circuit_vector, num_qubits, eps_gate=0.35, eps_angle=0.15):
#     qc = QuantumCircuit(num_qubits)
#     circuit_vector = np.asarray(circuit_vector, dtype=np.float32)
#     if circuit_vector.ndim == 1:
#         assert circuit_vector.size % 4 == 0, "vector_to_circuit expects multiple of 4"
#         circuit_vector = circuit_vector.reshape(-1, 4)
#     for gtype_raw, qb_raw, ang_norm, tgt_raw in circuit_vector:
#         gtype_clamped = np.clip(gtype_raw, 0.0, max(GATE_DECODING.keys()))
#         qb_clamped    = np.clip(qb_raw,   0.0, num_qubits - 1)
#         tgt_clamped   = np.clip(tgt_raw, -1.0, num_qubits - 1)
#         if (abs(gtype_clamped - 0.0) < eps_gate and
#             abs(qb_clamped - 0.0)    < eps_gate and
#             abs(ang_norm)            < eps_angle and
#             abs(tgt_clamped + 1.0)   < eps_gate):
#             continue
#         gate_type = int(round(gtype_clamped))
#         qubit     = int(round(qb_clamped))
#         tgt       = int(round(tgt_clamped))
#         angle = float(ang_norm) * math.pi
#         name = GATE_DECODING.get(gate_type, "I")
#         if name not in ("RX", "RY", "RZ"):
#             angle = 0.0
#         if name in ("CX", "CY", "CZ"):
#             if tgt < 0 or tgt >= num_qubits or tgt == qubit:
#                 continue
#         if name == "H":   qc.h(qubit)
#         elif name == "RX": qc.rx(angle, qubit)
#         elif name == "RY": qc.ry(angle, qubit)
#         elif name == "RZ": qc.rz(angle, qubit)
#         elif name == "X":  qc.x(qubit)
#         elif name == "Y":  qc.y(qubit)
#         elif name == "Z":  qc.z(qubit)
#         elif name == "CX": qc.cx(qubit, tgt)
#         elif name == "CY": qc.cy(qubit, tgt)
#         elif name == "CZ": qc.cz(qubit, tgt)
#     return qc

def vector_to_circuit(circuit_vector, num_qubits, eps_gate=0.35, eps_angle=0.15):
    """
    Decode a [L,4] or flat vector into a QuantumCircuit.
    - ONE-QUBIT gates ignore the 'target' value even if it's not -1.
    - TWO-QUBIT gates (CX, CY, CZ) require a valid 'target' != qubit.
    """
    ONEQ = {"H", "RX", "RY", "RZ", "X", "Y", "Z"}
    TWOQ = {"CX", "CY", "CZ"}

    qc = QuantumCircuit(num_qubits)
    circuit_vector = np.asarray(circuit_vector, dtype=np.float32)
    if circuit_vector.ndim == 1:
        assert circuit_vector.size % 4 == 0, "vector_to_circuit expects multiple of 4"
        circuit_vector = circuit_vector.reshape(-1, 4)

    max_code = max(GATE_DECODING.keys())

    for gtype_raw, qb_raw, ang_norm, tgt_raw in circuit_vector:
        # Clamp raw values and snap to valid ranges/indices
        gtype_clamped = float(np.clip(gtype_raw, 0.0, float(max_code)))
        qb_clamped    = float(np.clip(qb_raw,   0.0, float(num_qubits - 1)))
        tgt_clamped   = float(np.clip(tgt_raw, -1.0, float(num_qubits - 1)))

        # Fast path: skip an obvious "I,0,0,-1" padded row
        if (abs(gtype_clamped - 0.0) < eps_gate and
            abs(qb_clamped - 0.0)    < eps_gate and
            abs(ang_norm)            < eps_angle and
            abs(tgt_clamped + 1.0)   < eps_gate):
            continue

        # Snap to discrete indices (gate/qubits)
        gate_type = int(np.rint(gtype_clamped))
        qubit     = int(np.rint(qb_clamped))
        target    = int(np.rint(tgt_clamped))  # may be -1 sentinel

        # Map to gate name; fall back to identity if unknown
        name = GATE_DECODING.get(gate_type, "I")

        # Only RX/RY/RZ use angle; others force angle=0
        angle = float(ang_norm) * math.pi if name in ("RX", "RY", "RZ") else 0.0

        # Bounds safety for qubit index
        if qubit < 0 or qubit >= num_qubits:
            continue

        # ONE-QUBIT gates: apply on 'qubit' and IGNORE 'target'
        if name in ONEQ:
            if name == "H":   qc.h(qubit)
            elif name == "RX": qc.rx(angle, qubit)
            elif name == "RY": qc.ry(angle, qubit)
            elif name == "RZ": qc.rz(angle, qubit)
            elif name == "X":  qc.x(qubit)
            elif name == "Y":  qc.y(qubit)     # always single-qubit
            elif name == "Z":  qc.z(qubit)
            # 'I' or anything else: do nothing
            continue

        # TWO-QUBIT gates: require a valid distinct target
        if name in TWOQ:
            if target < 0 or target >= num_qubits or target == qubit:
                # invalid two-qubit specification; skip
                continue
            if name == "CX": qc.cx(qubit, target)
            elif name == "CY": qc.cy(qubit, target)
            elif name == "CZ": qc.cz(qubit, target)
            continue

        # Unknown gate name => ignore (treat as identity)
        # (No-op)
    return qc


def save_circuit_image(qc, filename):
    ensure_parent_dir(filename)
    qc.draw(output="mpl")
    plt.savefig(filename, bbox_inches="tight")
    plt.close()

def save_loss_plot(train_losses, val_losses, save_path):
    ensure_parent_dir(save_path)
    plt.figure()
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses,  label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE")
    plt.title("Training & Validation Loss")
    plt.grid(True); plt.legend()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()

# =========================================================
# Best-of-run unitary metric (Frobenius norm)
# =========================================================
def circuit_to_unitary(qc, reverse=True):
    """
    Build a unitary matrix from a QuantumCircuit.
    reverse=True matches the dataset convention (reverse_qubit_order).
    Returns a complex np.ndarray of shape [2**n, 2**n].
    """
    U = Operator(qc).data  # complex np array
    if reverse:
        U = reverse_qubit_order(U)
    return U

import math
import numpy as np

def avg_gate_fidelity(U_pred: np.ndarray, U_tgt: np.ndarray) -> float:
    d = U_pred.shape[0]
    overlap = np.trace(np.conjugate(U_tgt.T) @ U_pred)
    F_process = (np.abs(overlap) ** 2) / (d ** 2)  # process fidelity
    return float((d * F_process + 1) / (d + 1))    # average gate fidelity

def frobenius_norm_phase_invariant(U_pred: np.ndarray, U_tgt: np.ndarray, normalize: bool = True) -> float:
    """
    Compute Frobenius distance between two unitaries, invariant to global phase.
    Args:
        U_pred: predicted unitary (d x d matrix)
        U_tgt: target unitary (d x d matrix)
        normalize: if True, divide by sqrt(d) so values lie in [0, 2]
    """
    d = U_pred.shape[0]
    overlap = np.trace(np.conjugate(U_tgt.T) @ U_pred)  # Tr(V†U)
    # Min Frobenius distance squared after optimal phase alignment
    val_sq = max(0.0, 2.0 * d - 2.0 * np.abs(overlap))
    val = math.sqrt(val_sq)
    if normalize:
        val /= math.sqrt(d)  # keep in [0, 2]
    return float(val)

def frobenius_norm(U_pred: np.ndarray, U_tgt: np.ndarray, normalize: bool = False) -> float:
    """
    Frobenius distance between two unitaries: ||U_pred - U_tgt||_F.
    If normalize=True, returns ||U_pred - U_tgt||_F / sqrt(dim).
    """
    assert U_pred.shape == U_tgt.shape, "Unitary shapes must match"
    diff = U_pred - U_tgt
    val = np.linalg.norm(diff, 'fro')
    if normalize:
        d = U_pred.shape[0]
        val = val / math.sqrt(d)
    return float(np.real(val))
# =========================================================
# Penalty for predicting Identity ('I'=0) on real rows
# =========================================================
ID_SIGMA   = 0.45   # how sharply to detect "near 0"
ID_LAMBDA  = 0.15   # weight of the identity penalty (tune as needed)

def identity_soft_mask(gtype_raw: torch.Tensor, sigma: float = ID_SIGMA) -> torch.Tensor:
    """Smooth indicator (0..1) that gate_type is near Identity (0). Accepts [...]-shaped tensors."""
    return torch.clamp(torch.exp(-0.5 * ((gtype_raw - 0.0) / sigma) ** 2), 0.0, 1.0)


# =========================================================
# Dataset (ALWAYS stores labels with length MAX_GATES * 4)
# =========================================================
class UnitaryDataset(Dataset):
    """
    data   : flat real+imag unitary (float32 CPU) of length d_state
    labels : flattened circuit vector [MAX_GATES*4] (float32 CPU)
    """
    def __init__(self, num_qubits, d_state, data_dir, train_gates,
                 existing_data=None, existing_labels=None,
                 new_samples=0):
        self.num_qubits = num_qubits
        self.train_gates = int(train_gates)
        self.d_state    = d_state
        self.data_dir   = data_dir

        ensure_dir(self.data_dir)
        data_list, label_list = [], []

        # Load mean/std if present
        self.mean = None
        self.std  = None
        meta_path = os.path.join(self.data_dir, "meta.json")
        if os.path.exists(meta_path):
            with open(meta_path, "r") as f:
                meta = json.load(f)
            if int(meta.get("d_state", 0)) == d_state and int(meta.get("max_gates", 0)) == MAX_GATES:
                self.mean = torch.tensor(meta["mean"], dtype=torch.float32)
                self.std  = torch.tensor(meta["std"],  dtype=torch.float32)

        # Bring in existing
        if existing_data is not None and existing_labels is not None:
            fixed_data  = []
            fixed_label = []
            for d, l in zip(existing_data, existing_labels):
                d = self._fix_data_size(torch.tensor(d), d_state)
                l = self._fix_label_size(torch.tensor(l), MAX_GATES * 4)
                fixed_data.append(d)
                fixed_label.append(l)
            data_list.extend(fixed_data)
            label_list.extend(fixed_label)

        # Uniqueness set AFTER fixing size
        label_keys = {self._label_key(t) for t in label_list}

        # Add new unique samples
        added = 0
        tries = 0
        while added < int(new_samples):
            tries += 1

            # -------- choose number of gates for this sample (fixed vs mixed) --------
            if USE_MIXED_LENGTHS:
                # Random L in [MIN_GEN_GATES, MAX_GATES]
                L = int(np.random.randint(MIN_GEN_GATES, MAX_GATES + 1))
            else:
                # Fixed L = train_gates
                L = int(self.train_gates)

            qc, rows = create_random_circuit_fixed_len(self.num_qubits, L)
            U = reverse_qubit_order(Operator(qc).data)
            unitary = torch.cat([
                torch.tensor(U.real, dtype=torch.float32).flatten(),
                torch.tensor(U.imag, dtype=torch.float32).flatten()
            ])
            unitary = self._fix_data_size(unitary, d_state)
            rows_padded = pad_rows_to_max_gates(rows, MAX_GATES)
            label = rows_padded.flatten()
            key = self._label_key(label)
            if key in label_keys:
                continue
            label_keys.add(key)
            data_list.append(unitary)
            label_list.append(label)
            added += 1

        if len(data_list) == 0:
            # Fallback single sample
            L = max(1, self.train_gates) if not USE_MIXED_LENGTHS else max(1, MIN_GEN_GATES)
            qc, rows = create_random_circuit_fixed_len(self.num_qubits, L)
            U = reverse_qubit_order(Operator(qc).data)
            unitary = torch.cat([
                torch.tensor(U.real, dtype=torch.float32).flatten(),
                torch.tensor(U.imag, dtype=torch.float32).flatten()
            ])
            unitary = self._fix_data_size(unitary, d_state)
            rows_padded = pad_rows_to_max_gates(rows, MAX_GATES)
            label = rows_padded.flatten()
            data_list.append(unitary)
            label_list.append(label)

        self.data   = torch.stack(data_list,  dim=0).contiguous()
        self.labels = torch.stack(label_list, dim=0).contiguous()

        # Compute dataset mean/std if missing
        if self.mean is None or self.std is None:
            mean = self.data.mean(dim=0)
            var  = self.data.var(dim=0, unbiased=False)
            std  = torch.sqrt(var + 1e-6)
            self.mean = mean
            self.std  = torch.clamp(std, min=1e-3)
            with open(meta_path, "w") as f:
                json.dump({
                    "mean": self.mean.tolist(),
                    "std":  self.std.tolist(),
                    "d_state": d_state,
                    "max_gates": MAX_GATES
                }, f)

        print(f"[DATA] Unique added: {added}/{tries} (tries≈{tries})")
        print(f"[DATA] Final dataset size: {len(self.data)} samples")
        print(f"[DATA] Data tensor shape:   {tuple(self.data.shape)}")
        print(f"[DATA] Labels tensor shape: {tuple(self.labels.shape)} (expected second dim {MAX_GATES*4})")

    @staticmethod
    def _label_key(t: torch.Tensor) -> bytes:
        return t.detach().cpu().to(torch.float32).numpy().tobytes()

    @staticmethod
    def _fix_label_size(t: torch.Tensor, expected_len: int) -> torch.Tensor:
        t = t.flatten().to(torch.float32)
        cur = t.numel()
        if cur == expected_len: return t
        if cur > expected_len:  return t[:expected_len]
        missing = expected_len - cur
        n_slots = (missing + 3)//4
        pad_gate = torch.tensor([0.0, 0.0, 0.0, -1.0], dtype=torch.float32)
        pad = pad_gate.repeat(n_slots)[:missing]
        return torch.cat([t, pad], dim=0)

    @staticmethod
    def _fix_data_size(t: torch.Tensor, expected_len: int) -> torch.Tensor:
        t = t.flatten().to(torch.float32)
        cur = t.numel()
        if cur == expected_len: return t
        if cur > expected_len:  return t[:expected_len]
        return torch.cat([t, torch.zeros(expected_len - cur, dtype=torch.float32)], dim=0)

    def __len__(self): return self.data.size(0)

    def __getitem__(self, idx):
        x = self.data[idx]
        x = (x - self.mean) / (self.std + 1e-6)
        x = torch.nan_to_num(x, nan=0.0, posinf=1e4, neginf=-1e4)
        y = self.labels[idx]
        y = torch.nan_to_num(y, nan=0.0, posinf=1e4, neginf=-1e4)
        return x, y

# =========================================================
# Model
# =========================================================
class ResidualFFN(nn.Module):
    def __init__(self, d_model, mult=4, p_drop=0.3):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.ffn  = nn.Sequential(
            nn.Linear(d_model, d_model*mult),
            nn.GELU(),
            nn.Dropout(p_drop),
            nn.Linear(d_model*mult, d_model),
            nn.Dropout(p_drop),
        )
    def forward(self, x):
        return x + self.ffn(self.norm(x))

class QuantumCircuitModel(nn.Module):
    def __init__(self, d_state, train_gates,
                 mamba_d_model=768, mamba_d_state=128,
                 d_conv=4, expand=2, p_drop=0.1
                 ):
        super().__init__()
        self.num_gates = train_gates
        self.out_per_gate = 4
        self.d_model = mamba_d_model

        self.in_norm = nn.LayerNorm(d_state)
        self.fc_in   = nn.Linear(d_state, self.num_gates * mamba_d_model)

        self.mamba   = Mamba(d_model=mamba_d_model, d_state=mamba_d_state,
                             d_conv=d_conv, expand=expand)
        self.post_mb_norm = nn.LayerNorm(mamba_d_model)
        self.block = ResidualFFN(mamba_d_model, mult=4, p_drop=p_drop)

        self.fc_out = nn.Linear(mamba_d_model, self.out_per_gate)

        nn.init.xavier_uniform_(self.fc_in.weight);  nn.init.zeros_(self.fc_in.bias)
        nn.init.xavier_uniform_(self.fc_out.weight); nn.init.zeros_(self.fc_out.bias)

        # one-shot debug toggle
        self._printed_once = False

    def _maybe_print(self, msg):
        if DEBUG_EVERY_FORWARD or not self._printed_once:
            print(msg)

    def forward(self, x):  # x: [B, d_state]
        B = x.size(0)
        self._maybe_print(f"[MODEL] input: {tuple(x.shape)}")

        x = self.in_norm(x)
        self._maybe_print(f"[MODEL] after in_norm: {tuple(x.shape)}")

        x = self.fc_in(x)
        self._maybe_print(f"[MODEL] after fc_in: {tuple(x.shape)}  (expect [B, {self.num_gates*self.d_model}])")

        x = x.view(B, self.num_gates, self.d_model)
        self._maybe_print(f"[MODEL] after view -> seq: {tuple(x.shape)}  (L={self.num_gates}, D={self.d_model})")

        x = self.mamba(x)
        self._maybe_print(f"[MODEL] after Mamba: {tuple(x.shape)}")

        x = self.post_mb_norm(x)
        self._maybe_print(f"[MODEL] after post_mb_norm: {tuple(x.shape)}")

        x = self.block(x)
        self._maybe_print(f"[MODEL] after ResidualFFN: {tuple(x.shape)}")

        raw = self.fc_out(x)  # [B,L,4]
        self._maybe_print(f"[MODEL] after fc_out (raw): {tuple(raw.shape)}")

        angle = torch.tanh(raw[..., 2])
        gate_type = raw[..., 0]
        qubit     = raw[..., 1]
        target    = raw[..., 3]
        out = torch.stack([gate_type, qubit, angle, target], dim=-1)
        self._maybe_print(f"[MODEL] stacked out: {tuple(out.shape)}")

        out = out.reshape(B, self.num_gates * 4)
        self._maybe_print(f"[MODEL] final flat: {tuple(out.shape)} ; fourL={out.size(1)} L={out.size(1)//4}")

        self._printed_once = True
        return out

# =========================================================
# Warmup + Cosine LR
# =========================================================
class WarmupCosine:
    def __init__(self, optimizer, warmup_epochs, total_epochs, base_lr):
        self.opt = optimizer
        self.warm = max(1, warmup_epochs)
        self.total = max(self.warm+1, total_epochs)
        self.base = base_lr
    def step(self, epoch):
        if epoch < self.warm:
            lr = self.base * float(epoch + 1) / float(self.warm)
        else:
            t = (epoch - self.warm) / max(1, (self.total - self.warm))
            lr = 0.5 * self.base * (1 + math.cos(math.pi * t))
        for pg in self.opt.param_groups:
            pg["lr"] = lr

# =========================================================
# Main
# =========================================================
if __name__ == "__main__":
    seed_everything(SEED)

    # ----------------- Config -----------------
    num_qubits  = 4

    # ---- Circuit generation settings ----
    USE_MIXED_LENGTHS = True      # True: random lengths in [MIN_GEN_GATES, MAX_GATES]; False: fixed length
    MIN_GEN_GATES     = 5         # used only when USE_MIXED_LENGTHS = True
    # MAX_GATES already defined above

    # Model always predicts MAX_GATES rows (masking ignores pads or extra rows)
    TRAIN_GATES = MAX_GATES
    AUTO_ALIGN_LENGTH_FILTER = False    # automatically keep all L in [MIN_GEN_GATES..MAX_GATES]
    FIXED_TRAIN_LENGTH = 10  # <-- set this to the specific L you want when fixed mode is used


    d_state     = 2 ** num_qubits * 2 ** num_qubits * 2
    batch_size  = 128
    num_epochs  = 100

    base_lr   = 1e-4
    warmup_ep = 3
    grad_clip = 0.5

    # # ---- Length filtering policy (auto-aligned with your choice) ----
    # AUTO_ALIGN_LENGTH_FILTER = True  # True => ALLOWED_LENGTHS auto-matches mode; False => use MANUAL_ALLOWED_LENGTHS
    # MANUAL_ALLOWED_LENGTHS   = None  # e.g., {6,8,10} if AUTO_ALIGN_LENGTH_FILTER = False

    # if AUTO_ALIGN_LENGTH_FILTER:
    #     if USE_MIXED_LENGTHS:
    #         ALLOWED_LENGTHS = set(range(MIN_GEN_GATES, MAX_GATES + 1))
    #     else:
    #         # fixed-length mode => keep only that length
    #         ALLOWED_LENGTHS = {int(TRAIN_GATES)} if TRAIN_GATES <= MAX_GATES else {MAX_GATES}
    #     print(f"[LENGTH FILTER] AUTO mode -> ALLOWED_LENGTHS = {sorted(ALLOWED_LENGTHS)[:5]}"
    #           f"{'...' if len(ALLOWED_LENGTHS) > 5 else ''}")
    # else:
    #     ALLOWED_LENGTHS = MANUAL_ALLOWED_LENGTHS
    #     print(f"[LENGTH FILTER] MANUAL mode -> ALLOWED_LENGTHS = {ALLOWED_LENGTHS}")

    # ---- Length filtering policy (auto-aligned with your choice) ----
    MANUAL_ALLOWED_LENGTHS   = None  # e.g., {6,8,10} if AUTO_ALIGN_LENGTH_FILTER = False
    gen_len_for_fixed_mode = FIXED_TRAIN_LENGTH

    # if AUTO_ALIGN_LENGTH_FILTER:
    #     if USE_MIXED_LENGTHS:
    #         ALLOWED_LENGTHS = set(range(MIN_GEN_GATES, MAX_GATES + 1))
    #     else:
    #         # fixed-length mode => keep only the generator's fixed length
    #         ALLOWED_LENGTHS = {int(gen_len_for_fixed_mode)}
    #     print(f"[LENGTH FILTER] AUTO mode -> ALLOWED_LENGTHS = {sorted(ALLOWED_LENGTHS)}")
    # else:
    #     ALLOWED_LENGTHS = MANUAL_ALLOWED_LENGTHS
    #     print(f"[LENGTH FILTER] MANUAL mode -> ALLOWED_LENGTHS = {ALLOWED_LENGTHS}")


    DETERMINISTIC_ORDER  = False

    dataset_dir = f"dataset_quantum_circuits/{num_qubits}q"
    ckpt_dir    = f"Checkpoints_quantum_circuits/{num_qubits}q_{TRAIN_GATES}g_mamba"
    img_dir     = f"quantum_circuit_img/{num_qubits}q_{TRAIN_GATES}g"
    plots_dir   = f"plots_quantum_circuits/{num_qubits}q_{TRAIN_GATES}g"

    ensure_dir(dataset_dir)
    ensure_dir(ckpt_dir)
    ensure_dir(img_dir)
    ensure_dir(plots_dir)
# --------------- Dataset grow/resume ---------------
    dataset_file = os.path.join(dataset_dir, f"dataset_max{MAX_GATES}g.pt")

    # Choose the L used by the generator when NOT mixed:

    if os.path.exists(dataset_file):
        saved = torch.load(dataset_file, map_location="cpu")
        existing_data   = list(saved.get("data", []))
        existing_labels = list(saved.get("labels", []))
        print(f"[DATA] Loaded existing dataset: {len(existing_data)} samples")
        dataset = UnitaryDataset(
            num_qubits, d_state, data_dir=dataset_dir,
            # IMPORTANT:
            train_gates = (MAX_GATES if USE_MIXED_LENGTHS else gen_len_for_fixed_mode),
            existing_data=existing_data,
            existing_labels=existing_labels,
            new_samples=NEW_SAMPLES_PER_RUN
        )
    else:
        dataset = UnitaryDataset(
            num_qubits, d_state, data_dir=dataset_dir,
            # IMPORTANT:
            train_gates = (MAX_GATES if USE_MIXED_LENGTHS else gen_len_for_fixed_mode),
            existing_data=None, existing_labels=None,
            new_samples=NEW_SAMPLES_PER_RUN
        )


    # # --------------- Dataset grow/resume ---------------
    # dataset_file = os.path.join(dataset_dir, f"dataset_max{MAX_GATES}g.pt")
    # if os.path.exists(dataset_file):
    #     saved = torch.load(dataset_file, map_location="cpu")
    #     existing_data   = list(saved.get("data", []))
    #     existing_labels = list(saved.get("labels", []))
    #     print(f"[DATA] Loaded existing dataset: {len(existing_data)} samples")
    #     dataset = UnitaryDataset(
    #         num_qubits, d_state, data_dir=dataset_dir,
    #         train_gates=MAX_GATES,
    #         existing_data=existing_data,
    #         existing_labels=existing_labels,
    #         new_samples=NEW_SAMPLES_PER_RUN
    #     )
    # else:
    #     dataset = UnitaryDataset(
    #         num_qubits, d_state, data_dir=dataset_dir, train_gates=MAX_GATES,
    #         existing_data=None, existing_labels=None,
    #         new_samples=NEW_SAMPLES_PER_RUN
    #     )

    # ---- Optional length filter (AUTO or MANUAL) ----
    # if ALLOWED_LENGTHS is not None:
    #     keep = []
    #     for i in range(len(dataset)):
    #         label = dataset.labels[i]
    #         L = 0
    #         rows = label.view(MAX_GATES, 4)
    #         for j in range(MAX_GATES):
    #             if is_padded_row(rows[j]): break
    #             L += 1
    #         if L in ALLOWED_LENGTHS:
    #             keep.append(i)
    #     print(f"[FILTER] Keeping {len(keep)} / {len(dataset)} samples with lengths in {ALLOWED_LENGTHS}")
    #     dataset = Subset(dataset, keep)
    # else:
    #     print("[FILTER] No length filtering applied (ALLOWED_LENGTHS=None).")

    # save full dataset if not using a Subset
    ensure_parent_dir(dataset_file)
    if not isinstance(dataset, Subset):
        torch.save({"data": dataset.data, "labels": dataset.labels}, dataset_file)
        print(f"[DATA] Saved dataset & meta to {dataset_file}")
    else:
        print("[DATA] Using a filtered Subset in RAM; original dataset file left untouched.")

    # # --------------- Splits / Loaders -------------------
    # n_total = len(dataset)
    # train_size = int(0.64 * n_total)
    # val_size   = int(0.16 * n_total)
    # test_size  = n_total - train_size - val_size
    # full_train_ds, val_base_ds, test_ds = random_split(dataset, [train_size, val_size, test_size])
    # print(f"[SPLIT] Train/Val/Test sizes: {len(full_train_ds)}/{len(val_base_ds)}/{len(test_ds)}")
# --------------- Splits / Loaders -------------------
    # n_total = len(dataset)
    # train_size = int(0.9 * n_total)
    # val_size   = int(0.05 * n_total)
    # test_size  = n_total - train_size - val_size
    # full_train_ds, val_base_ds, test_ds = random_split(dataset, [train_size, val_size, test_size])
    # print(f"[SPLIT] Train/Val/Test sizes: {len(full_train_ds)}/{len(val_base_ds)}/{len(test_ds)}")

    # # Always use the full training split (no train subset)
    # train_epoch_ds = full_train_ds


    # --------------- Splits / Loaders (frozen, reproducible) -------------------
    split_file = os.path.join(dataset_dir, f"split_{SEED}.pt")
    n_total = len(dataset)
    train_size = int(0.90 * n_total)
    val_size   = int(0.05 * n_total)
    test_size  = n_total - train_size - val_size

    if os.path.exists(split_file):
        idx = torch.load(split_file)
        train_idx, val_idx, test_idx = idx["train"], idx["val"], idx["test"]
    else:
        g = torch.Generator().manual_seed(SEED)
        full_train_ds, val_base_ds, test_ds = random_split(dataset, [train_size, val_size, test_size], generator=g)
        train_idx, val_idx, test_idx = full_train_ds.indices, val_base_ds.indices, test_ds.indices
        torch.save({"train": train_idx, "val": val_idx, "test": test_idx}, split_file)

    from torch.utils.data import Subset
    train_ds = Subset(dataset, train_idx)
    val_ds   = Subset(dataset, val_idx)
    test_ds  = Subset(dataset, test_idx)
    print(f"[SPLIT] Train/Val/Test sizes: {len(train_ds)}/{len(val_ds)}/{len(test_ds)}")

    # ---- Compute normalization stats on TRAIN ONLY and freeze them
    train_data = dataset.data[train_idx]  # raw stored tensors
    mean = train_data.mean(dim=0)
    std  = (train_data.var(dim=0, unbiased=False) + 1e-6).sqrt().clamp_min(1e-3)
    dataset.mean = mean
    dataset.std  = std

    # Use full train split every epoch
    train_epoch_ds = train_ds

    # if USE_TRAIN_SUBSET:
    #     n_total = len(full_train_ds)
    #     n_take = min(NUM_TRAIN_SAMPLES, n_total)
    #     rng = np.random.default_rng(SEED)
    #     indices = rng.choice(n_total, size=n_take, replace=False)
    #     train_epoch_ds = Subset(full_train_ds, indices)
    #     print(f"[SPLIT] Using subset of train: {len(train_epoch_ds)}")
    # else:
    #     train_epoch_ds = full_train_ds

    loader_kw = dict(batch_size=batch_size,
                     num_workers=8,
                     pin_memory=True,
                     persistent_workers=True,
                     drop_last=False)

    # if DETERMINISTIC_ORDER:
    #     g = torch.Generator()
    #     g.manual_seed(SEED)
    #     train_loader = DataLoader(train_epoch_ds, shuffle=False, generator=g, **loader_kw)
    # else:
    #     train_loader = DataLoader(train_epoch_ds, shuffle=True, **loader_kw)

    # val_loader = DataLoader(val_base_ds, shuffle=False, **loader_kw)

    if DETERMINISTIC_ORDER:
        g = torch.Generator().manual_seed(SEED)
        train_loader = DataLoader(train_epoch_ds, shuffle=False, generator=g, **loader_kw)
    else:
        train_loader = DataLoader(train_epoch_ds, shuffle=True, **loader_kw)

    val_loader = DataLoader(val_ds, shuffle=False, **loader_kw)

    # --------------- Model / Optim ----------------------
    # model = QuantumCircuitModel(
    #     d_state=d_state,
    #     train_gates=MAX_GATES,
    #     mamba_d_model=1024, mamba_d_state=128,
    #     d_conv=4, expand=2, p_drop=0.2,
    # ).to(device)

    model = QuantumCircuitModel(
        d_state=d_state,
        train_gates=MAX_GATES,
        mamba_d_model=1024,   # smaller than 1024 to cut capacity
        mamba_d_state=128,
        d_conv=4, expand=2,
        p_drop=0.3          # more dropout
    ).to(device)

    # print model output width once
    with torch.no_grad():
        dummy_out = model(torch.zeros(1, d_state, device=device))
        fourL = dummy_out.size(1)
        print(f"[MODEL] Output width (fourL): {fourL} -> L={fourL//4}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, betas=(0.9, 0.95), weight_decay=0.3)
    mse = nn.MSELoss(reduction="none")
    scheduler = WarmupCosine(optimizer, warmup_epochs=warmup_ep, total_epochs=num_epochs, base_lr=base_lr)
    scaler = GradScaler('cuda')
    # ---- Initialize tracking state before resume ----
    train_losses = []
    val_losses   = []
    best_val     = float("inf")
    best_epoch   = -1
    start_epoch  = 0

    # For Frobenius reporting (already present)
    best_frob_norm  = None
    best_frob_epoch = None

    # NEW: For Fidelity reporting
    best_fidelity = float('-inf')
    best_fidelity_epoch = None



    # # --------------- Resume (if exists) -----------------
    # last_ckpt_path    = os.path.join(ckpt_dir, "last_checkpoint.pt")
    # best_weights_path = os.path.join(ckpt_dir, "model_best.pt")

    # train_losses, val_losses = [], []
    # best_val = float("inf")
    # best_epoch = -1
    # start_epoch = 0

    # # Track best-of-run Frobenius norm
    # best_frob_norm = None
    # best_frob_epoch = None

    # if os.path.exists(last_ckpt_path):
    #     ck = torch.load(last_ckpt_path, map_location="cpu")
    #     try:
    #         model.load_state_dict(ck["model_state_dict"], strict=True)
    #         optimizer.load_state_dict(ck["optimizer_state_dict"])
    #         if "scaler_state_dict" in ck:
    #             scaler.load_state_dict(ck["scaler_state_dict"])
    #         train_losses = ck.get("train_losses", [])
    #         val_losses   = ck.get("val_losses", [])
    #         best_val     = ck.get("best_val_loss", float("inf"))
    #         best_epoch   = ck.get("best_epoch", -1)
    #         start_epoch  = ck.get("epoch", 0) + 1
    #         for pg in optimizer.param_groups:
    #             pg['lr'] = min(pg['lr'], 1e-4)
    #         print(f"[CKPT] Resumed from epoch {start_epoch}, best={best_val:.6f} (ep {best_epoch})")
    #     except Exception as e:
    #         print(f"[CKPT] Could not strictly load old checkpoint, starting fresh. Reason: {e}")

    # print("[CKPT] Resuming training run.")
    last_ckpt_path     = os.path.join(ckpt_dir, "last_checkpoint.pt")
    best_ckpt_path     = os.path.join(ckpt_dir, "best_checkpoint.pt")
    best_weights_path  = os.path.join(ckpt_dir, "model_best.pt")  # keep for images

    resume_path = best_ckpt_path if os.path.exists(best_ckpt_path) else (
                last_ckpt_path if os.path.exists(last_ckpt_path) else None)

    if resume_path is not None:
        ck = torch.load(resume_path, map_location="cpu")
        try:
            model.load_state_dict(ck["model_state_dict"], strict=True)
            optimizer.load_state_dict(ck["optimizer_state_dict"])
            if "scaler_state_dict" in ck:
                scaler.load_state_dict(ck["scaler_state_dict"])
            train_losses = ck.get("train_losses", [])
            val_losses   = ck.get("val_losses", [])
            best_val     = ck.get("best_val_loss", float("inf"))
            best_epoch   = ck.get("best_epoch", -1)
            best_fidelity       = ck.get("best_fidelity", float("-inf"))
            best_fidelity_epoch = ck.get("best_fidelity_epoch", None)
            best_frob_norm      = ck.get("best_frob_norm", None)
            best_frob_epoch     = ck.get("best_frob_epoch", None)

            # continue training from the epoch after the best one
            start_epoch  = int(best_epoch) + 1 if best_epoch is not None and best_epoch >= 0 else ck.get("epoch", 0) + 1

            # optional safety cap on LR if you want to keep it
            for pg in optimizer.param_groups:
                pg["lr"] = min(pg["lr"], 1e-4)

            print(f"[CKPT] Resuming from {os.path.basename(resume_path)} at best epoch {best_epoch} -> start at {start_epoch}")
        except Exception as e:
            print(f"[CKPT] Could not strictly load checkpoint, starting fresh. Reason: {e}")
    else:
        print("[CKPT] No checkpoint found. Starting fresh.")


    # Take a random dataset sample
    qc, rows = create_random_circuit_fixed_len(num_qubits=5, exact_gates=10)
    U_dataset = reverse_qubit_order(Operator(qc).data)

    # Rebuild from saved rows
    rows_padded = pad_rows_to_max_gates(rows, MAX_GATES)
    qc_rebuilt = vector_to_circuit(rows_padded, num_qubits=5)
    U_rebuilt = circuit_to_unitary(qc_rebuilt, reverse=True)

    # Check difference
    frob = frobenius_norm_phase_invariant(U_dataset, U_rebuilt, normalize=True)
    print("Frobenius norm between original and rebuilt:", frob)
    fidelity = avg_gate_fidelity(U_dataset, U_rebuilt)
    print(f"[VAL] Frobenius={frob:.4f}, Fidelity={fidelity:.4f}")


    # --------------- Training loop ---------------------
    rising_patience   = 10
    no_improve_pat    = 20
    rising_count      = 0
    no_improve_count  = 0

    printed_train_shapes = False
    printed_val_shapes   = False

    for epoch in range(start_epoch, num_epochs):
        epoch_start = time.time()
        scheduler.step(epoch)

        model.train()
        running = 0.0
        for unitary_inputs, target_circuits in train_loader:
            unitary_inputs  = unitary_inputs.to(device, non_blocking=False)
            target_circuits = target_circuits.to(device, non_blocking=False)  # [B, fourL]

            assert target_circuits.size(1) % 4 == 0, "Labels width must be divisible by 4"

            unitary_inputs  = torch.nan_to_num(unitary_inputs, nan=0.0, posinf=1e4, neginf=-1e4)
            target_circuits = torch.nan_to_num(target_circuits, nan=0.0, posinf=1e4, neginf=-1e4)

            # ---- build mask from the batch itself ----
            B, fourL = target_circuits.shape
            L = fourL // 4
            rows = target_circuits.view(B, L, 4).contiguous()
            is_pad_row = (
                (rows[...,0].round() == 0) &
                (rows[...,1].abs() < 1e-6) &
                (rows[...,2].abs() < 1e-6) &
                (rows[...,3].round() == -1)
            )
            mask_rows = (~is_pad_row).float()                              # [B, L]
            mask_full = mask_rows.unsqueeze(-1).expand(-1, -1, 4).reshape(B, fourL)  # [B, fourL]
            denom = mask_full.sum().clamp_min(1.0)

            if not printed_train_shapes:
                print(f"[TRAIN] B={B}, fourL={fourL}, L={L}")
                print(f"[TRAIN] mask_rows:{tuple(mask_rows.shape)}, mask_full:{tuple(mask_full.shape)}")
                printed_train_shapes = True

            optimizer.zero_grad(set_to_none=True)

            if AMP_DTYPE is not None:
                with autocast(device_type='cuda', dtype=AMP_DTYPE):
                    outputs = model(unitary_inputs)  # [B, fourL]
                    outputs = torch.nan_to_num(outputs, nan=0.0, posinf=1e6, neginf=-1e6)
                    targets = target_circuits
                    per_el = mse(outputs, targets)
                    masked_mse = (per_el * mask_full).sum() / denom

                    out_seq = outputs.view(B, L, 4)
                    gtype_pred = out_seq[..., 0]
                    qubit_pred = out_seq[..., 1]
                    targt_pred = out_seq[..., 3]
                    mask2q  = two_qubit_soft_mask(gtype_pred) * mask_rows
                    hinge   = same_qubit_hinge(qubit_pred, targt_pred)
                    penalty = (mask2q * hinge).sum() / mask2q.sum().clamp_min(1.0)


                    # Identity penalty (discourage predicting I on real rows)
                    id_mask = identity_soft_mask(gtype_pred)              # same shape as gtype_pred: [B, L]
                    id_penalty = (id_mask * mask_rows).sum() / mask_rows.sum().clamp_min(1.0)

                    # Total loss
                    loss = masked_mse + TWOQ_LAMBDA * penalty + ID_LAMBDA * id_penalty
            else:
                outputs = model(unitary_inputs)
                outputs = torch.nan_to_num(outputs, nan=0.0, posinf=1e6, neginf=-1e6)
                targets = target_circuits
                per_el = mse(outputs, targets)
                masked_mse = (per_el * mask_full).sum() / denom

                out_seq    = outputs.view(B, L, 4)
                gtype_pred = out_seq[..., 0]
                qubit_pred = out_seq[..., 1]
                targt_pred = out_seq[..., 3]

                # existing two-qubit penalty
                mask2q  = two_qubit_soft_mask(gtype_pred) * mask_rows
                hinge   = same_qubit_hinge(qubit_pred, targt_pred)
                penalty = (mask2q * hinge).sum() / mask2q.sum().clamp_min(1.0)

                # NEW: identity penalty (ignore padded rows via mask_rows)
                id_mask    = identity_soft_mask(gtype_pred)
                id_penalty = (id_mask * mask_rows).sum() / mask_rows.sum().clamp_min(1.0)

                loss = masked_mse + TWOQ_LAMBDA * penalty + ID_LAMBDA * id_penalty



            if not torch.isfinite(loss):
                for pg in optimizer.param_groups:
                    pg['lr'] = max(pg['lr'] * 0.5, 1e-6)
                print("[WARN] Non-finite loss encountered. Skipping batch. LR ->",
                      optimizer.param_groups[0]['lr'])
                continue

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            running += float(loss.detach().cpu())

        train_loss = running / max(1, len(train_loader))

        # --------- Validation ---------
        model.eval()
        v_running = 0.0
        best_sample_pair = None
        best_sample_loss = None

        with torch.no_grad():
            for unitary_inputs, target_circuits in val_loader:
                unitary_inputs  = unitary_inputs.to(device, non_blocking=False)
                target_circuits = target_circuits.to(device, non_blocking=False)

                assert target_circuits.size(1) % 4 == 0
                unitary_inputs  = torch.nan_to_num(unitary_inputs, nan=0.0, posinf=1e4, neginf=-1e4)
                target_circuits = torch.nan_to_num(target_circuits, nan=0.0, posinf=1e4, neginf=-1e4)

                B, fourL = target_circuits.shape
                L = fourL // 4
                rows = target_circuits.view(B, L, 4).contiguous()
                is_pad_row = (
                    (rows[...,0].round() == 0) &
                    (rows[...,1].abs() < 1e-6) &
                    (rows[...,2].abs() < 1e-6) &
                    (rows[...,3].round() == -1)
                )
                mask_rows = (~is_pad_row).float()
                mask_full = mask_rows.unsqueeze(-1).expand(-1, -1, 4).reshape(B, fourL)
                denom = mask_full.sum().clamp_min(1.0)

                if not printed_val_shapes:
                    avg_rows = mask_rows.sum(dim=1).float().mean().item()
                    print(f"[VAL] mean non-padded rows per sample: {avg_rows:.2f}")

                    # print(f"[VAL]   B={B}, fourL={fourL}, L={L}")
                    # print(f"[VAL]   mask_rows:{tuple(mask_rows.shape)}, mask_full:{tuple(mask_full.shape)}")
                    printed_val_shapes = True

                if AMP_DTYPE is not None:
                    with autocast(device_type='cuda', dtype=AMP_DTYPE):
                        outputs = model(unitary_inputs)
                        outputs = torch.nan_to_num(outputs, nan=0.0, posinf=1e6, neginf=-1e6)
                        per_el = mse(outputs, target_circuits)
                        masked_mse = (per_el * mask_full).sum() / denom
                        out_seq   = outputs.view(B, L, 4)
                        gtype_pred = out_seq[..., 0]
                        qubit_pred = out_seq[..., 1]
                        targt_pred = out_seq[..., 3]
                        mask2q     = two_qubit_soft_mask(gtype_pred) * mask_rows
                        hinge   = same_qubit_hinge(qubit_pred, targt_pred)
                        penalty = (mask2q * hinge).sum() / mask2q.sum().clamp_min(1.0)
                        id_mask    = identity_soft_mask(gtype_pred)
                        id_penalty = (id_mask * mask_rows).sum() / mask_rows.sum().clamp_min(1.0)
                        v_loss  = masked_mse + TWOQ_LAMBDA * penalty + ID_LAMBDA * id_penalty
                else:
                    outputs = model(unitary_inputs)
                    outputs = torch.nan_to_num(outputs, nan=0.0, posinf=1e6, neginf=-1e6)
                    per_el = mse(outputs, target_circuits)
                    masked_mse = (per_el * mask_full).sum() / denom
                    out_seq   = outputs.view(B, L, 4)
                    gtype_pred = out_seq[..., 0]
                    qubit_pred = out_seq[..., 1]
                    targt_pred = out_seq[..., 3]
                    mask2q     = two_qubit_soft_mask(gtype_pred) * mask_rows
                    hinge   = same_qubit_hinge(qubit_pred, targt_pred)
                    penalty = (mask2q * hinge).sum() / mask2q.sum().clamp_min(1.0)
                    id_mask    = identity_soft_mask(gtype_pred)
                    id_penalty = (id_mask * mask_rows).sum() / mask_rows.sum().clamp_min(1.0)
                    v_loss  = masked_mse + TWOQ_LAMBDA * penalty + ID_LAMBDA * id_penalty

                if not torch.isfinite(v_loss):
                    continue

                v_running += float(v_loss.detach().cpu())

                # pick best sample by masked per-sample loss
                diff = (outputs - target_circuits).view(B, L, 4)
                per_row = diff.pow(2).mean(dim=-1) * mask_rows
                per_sample = per_row.sum(dim=1) / mask_rows.sum(dim=1).clamp_min(1.0)
                b_idx = torch.argmin(per_sample)
                b_best = per_sample[b_idx].item()
                if (best_sample_loss is None) or (b_best < best_sample_loss):
                    best_sample_loss = b_best
                    pred_vec_full = outputs[b_idx].detach().float().cpu().view(L, 4).numpy()
                    tgt_vec_full  = target_circuits[b_idx].detach().float().cpu().view(L, 4).numpy()
                    Ltrue = int(mask_rows[b_idx].sum().item())
                    best_sample_pair = (pred_vec_full[:Ltrue], tgt_vec_full[:Ltrue])

        val_loss = v_running / max(1, len(val_loader))
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        improved = val_loss < best_val - 1e-12
        if improved:
            best_val   = val_loss
            best_epoch = epoch
            rising_count = 0
            no_improve_count = 0
            ensure_parent_dir(best_weights_path)
            torch.save(model.state_dict(), best_weights_path)
            best_ckpt_path = os.path.join(ckpt_dir, "best_checkpoint.pt")
            ensure_parent_dir(best_ckpt_path)
            torch.save({
                "epoch": epoch,  # epoch index at which best was observed
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "best_val_loss": best_val,
                "best_epoch": epoch,  # record best explicitly
                "train_losses": train_losses,
                "val_losses": val_losses,
                "best_fidelity": best_fidelity,
                "best_fidelity_epoch": best_fidelity_epoch,
                "best_frob_norm": best_frob_norm,
                "best_frob_epoch": best_frob_epoch,
                "meta": {
                    "num_qubits": num_qubits,
                    "train_gates": TRAIN_GATES,
                    "max_gates": MAX_GATES,
                    "d_state": d_state,
                    "timestamp": ts()
                }
            }, best_ckpt_path)
            if best_sample_pair is not None:
                pred_vec, tgt_vec = best_sample_pair
                qc_pred   = vector_to_circuit(pred_vec, num_qubits)
                qc_target = vector_to_circuit(tgt_vec, num_qubits)
                save_circuit_image(qc_target, os.path.join(img_dir, f"best_target_epoch{epoch+1}.png"))
                save_circuit_image(qc_pred,   os.path.join(img_dir, f"best_pred_epoch{epoch+1}.png"))

                # ---- Frobenius norm for best-of-run sample
                U_pred = circuit_to_unitary(qc_pred, reverse=True)
                U_tgt  = circuit_to_unitary(qc_target, reverse=True)
                this_frob = frobenius_norm_phase_invariant(U_pred, U_tgt, normalize=True)  # set True to get normalized value
                best_frob_norm  = this_frob
                best_frob_epoch = epoch + 1
                print(f"[METRIC] Frobenius norm (best-of-run so far) at epoch {best_frob_epoch}: {best_frob_norm:.6e}")


        else:
            no_improve_count += 1
            if len(val_losses) >= 2 and val_losses[-1] > val_losses[-2] + 1e-12:
                rising_count += 1
            else:
                rising_count = 0

        save_loss_plot(train_losses, val_losses,
                       os.path.join(plots_dir, f"loss_plot_{ts_tag()}.png"))

        ensure_parent_dir(last_ckpt_path)
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "best_val_loss": best_val,
            "best_epoch": best_epoch,
            "train_losses": train_losses,
            "val_losses": val_losses,
            "meta": {
                "num_qubits": num_qubits,
                "train_gates": TRAIN_GATES,
                "max_gates": MAX_GATES,
                "d_state": d_state,
                "timestamp": ts()
            }
        }, last_ckpt_path)

        # # ---- Frobenius norm for best sample of this epoch (not just best-of-run)
        # if best_sample_pair is not None:
        #     pred_vec, tgt_vec = best_sample_pair
        #     qc_pred   = vector_to_circuit(pred_vec, num_qubits)
        #     qc_target = vector_to_circuit(tgt_vec, num_qubits)
        #     U_pred = circuit_to_unitary(qc_pred, reverse=True)
        #     U_tgt  = circuit_to_unitary(qc_target, reverse=True)
        #     this_frob = frobenius_norm_phase_invariant(U_pred, U_tgt, normalize=True)
        #     print(f"[METRIC] Frobenius norm (epoch {epoch+1}): {this_frob:.6e}")
# ---- Fidelity & Frobenius for the best sample of this epoch
        if best_sample_pair is not None:
            pred_vec, tgt_vec = best_sample_pair
            qc_pred   = vector_to_circuit(pred_vec, num_qubits)
            qc_target = vector_to_circuit(tgt_vec, num_qubits)
            U_pred = circuit_to_unitary(qc_pred, reverse=True)
            U_tgt  = circuit_to_unitary(qc_target, reverse=True)

            # Per-epoch metrics
            this_frob = frobenius_norm_phase_invariant(U_pred, U_tgt, normalize=True)
            this_fid  = avg_gate_fidelity(U_pred, U_tgt)

            # Update bests
            if (best_frob_norm is None) or (this_frob < best_frob_norm):
                best_frob_norm  = this_frob
                best_frob_epoch = epoch + 1
            if this_fid > best_fidelity:
                best_fidelity        = this_fid
                best_fidelity_epoch  = epoch + 1

            # Pretty strings for best-so-far
            bf   = "n/a" if best_fidelity_epoch is None else f"{best_fidelity:.6f} (ep {best_fidelity_epoch})"
            bfro = "n/a" if best_frob_epoch     is None else f"{best_frob_norm:.6e} (ep {best_frob_epoch})"

            # Print all 4 every epoch
            print(f"[METRIC] Epoch {epoch+1}: "
                f"Fidelity={this_fid:.6f} | Best Fidelity={bf} | "
                f"Frobenius={this_frob:.6e} | Best Frobenius={bfro}")
        else:
            # If no best sample was identified this epoch, still echo best-so-far
            bf   = "n/a" if best_fidelity_epoch is None else f"{best_fidelity:.6f} (ep {best_fidelity_epoch})"
            bfro = "n/a" if best_frob_epoch     is None else f"{best_frob_norm:.6e} (ep {best_frob_epoch})"
            print(f"[METRIC] Epoch {epoch+1}: Fidelity=n/a | Best Fidelity={bf} | Frobenius=n/a | Best Frobenius={bfro}")

        elapsed = time.time() - epoch_start
        print(f"[{ts()}] Epoch {epoch+1}/{num_epochs} | "
              f"Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f} | "
              f"Best: {best_val:.6f} (ep {best_epoch+1}) | "
              f"rise:{rising_count}/{rising_patience} noimp:{no_improve_count}/{no_improve_pat} | "
              f"Time: {elapsed:.2f}s")

        if rising_count >= rising_patience or no_improve_count >= no_improve_pat:
            print(f"[STOP] Early stopping (rising={rising_count}/{rising_patience}, "
                  f"no_improve={no_improve_count}/{no_improve_pat}).")
            break

    # ---- Final Frobenius report
    if best_frob_norm is not None:
        print(f"[RESULT] Best-of-run Frobenius norm: {best_frob_norm:.6e} (epoch {best_frob_epoch})")
    else:
        print("[RESULT] No Frobenius norm computed (no validation improvement saved).")
        # ---- Final Fidelity report
    if best_fidelity_epoch is not None:
        print(f"[RESULT] Best-of-run Fidelity: {best_fidelity:.6f} (epoch {best_fidelity_epoch})")
    else:
        print("[RESULT] No Fidelity computed.")


    print("[DONE] Training complete.")
