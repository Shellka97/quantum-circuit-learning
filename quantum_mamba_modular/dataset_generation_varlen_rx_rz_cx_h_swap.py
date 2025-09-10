# -*- coding: utf-8 -*-
"""
Variable-length 2-qubit dataset generator (≤10 gates) using gate set:
RX, RZ, CX, H, SWAP.

- Unitary input shape: [N, 32] (real[16] || imag[16])
- Labels per step (T=10): gate_type, control, target, angle_sin_cos, per-step EOS
- Also returns categorical EOS position (length-1)
- Includes loss masks: angle_mask, control_mask, target_mask
- Deduplication via persistent hash over true (unpadded) circuit
"""

from __future__ import annotations
import os, json, math, hashlib, random
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch

# --- Qiskit is used for exact unitaries ---
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator

# =========================
# 1) Gate set & constants
# =========================
GATE_ENCODING = {"RX": 0, "RZ": 1, "CX": 2, "H": 3, "SWAP": 4}
ID2GATE = {v: k for k, v in GATE_ENCODING.items()}

ROT_GATES = {GATE_ENCODING["RX"], GATE_ENCODING["RZ"]}  # parametric, 1-qubit
ENT_GATES = {GATE_ENCODING["CX"], GATE_ENCODING["SWAP"]}  # 2-qubit, no angle
H_ID = GATE_ENCODING["H"]  # 1-qubit, no angle

NUM_QUBITS = 2
MAX_GATES = 10
UNITARY_VEC_SIZE = 2 * (2 ** NUM_QUBITS) ** 2  # 32

# =========================
# 2) Angle helpers
# =========================
def wrap_to_pi(theta: float) -> float:
    """Wrap angle to (-pi, pi]."""
    t = (theta + np.pi) % (2 * np.pi) - np.pi
    # put -pi -> +pi for consistency
    return np.pi if np.isclose(t, -np.pi) else t

def quantize_angle(theta: float, ndigits: int = 3) -> float:
    """Quantize angle for dedupe hashing."""
    return round(wrap_to_pi(theta), ndigits)

def maybe_snap_to_grid(theta: float, eps: float = 1e-3) -> float:
    """(Optional) Snap to nearby special angles to help learning/dedupe."""
    specials = [0.0, 0.5*np.pi, np.pi, -0.5*np.pi, -np.pi]
    for s in specials:
        if abs(wrap_to_pi(theta - s)) < eps:
            return s
    return theta

# =========================
# 3) Circuit sampling
# =========================
def sample_length() -> int:
    """Bias to 3–7 if desired; here: simple weighted buckets."""
    buckets = [(1,2,0.10), (3,5,0.40), (6,8,0.35), (9,10,0.15)]
    r = random.random()
    cum = 0.0
    for lo, hi, p in buckets:
        cum += p
        if r <= cum:
            return random.randint(lo, hi)
    return random.randint(3,7)

def sample_gate() -> int:
    """Uniform over the 5 gates; adjust if you want bias."""
    return random.randint(0, 4)

def sample_angle() -> float:
    """Mix of uniform and discrete (π/2 grid) for RX/RZ."""
    if random.random() < 0.5:
        theta = random.random() * 2 * np.pi  # uniform [0, 2π)
    else:
        k = random.choice([-4,-3,-2,-1,0,1,2,3,4])
        theta = k * (np.pi/4)
    return maybe_snap_to_grid(theta, eps=1e-3)

# =========================
# 4) Apply gates in Qiskit
# =========================
def build_qiskit_circuit(seq: List[Tuple[int,int,int,Optional[float]]]) -> QuantumCircuit:
    """
    seq = list of (gate_id, control, target, angle_or_None)
    Conventions:
      - RX/RZ/H: control=0 (unused), target is acted-on qubit
      - CX: control!=target
      - SWAP: (control,target) is ordered (min,max)
    """
    qc = QuantumCircuit(NUM_QUBITS)
    for gid, c, t, ang in seq:
        if gid == GATE_ENCODING["RX"]:
            qc.rx(ang, t)
        elif gid == GATE_ENCODING["RZ"]:
            qc.rz(ang, t)
        elif gid == GATE_ENCODING["CX"]:
            qc.cx(c, t)
        elif gid == GATE_ENCODING["H"]:
            qc.h(t)
        elif gid == GATE_ENCODING["SWAP"]:
            qc.swap(c, t)
        else:
            raise ValueError(f"Unknown gate id: {gid}")
    return qc

def unitary_to_vec32(U: np.ndarray) -> np.ndarray:
    """Flatten 2x2-qubit unitary into length-32 real vector (real || imag)."""
    real = np.real(U).reshape(-1).astype(np.float32)
    imag = np.imag(U).reshape(-1).astype(np.float32)
    return np.concatenate([real, imag], axis=0)  # (32,)

# =========================
# 5) Dedup hashing
# =========================
def seq_hash(seq: List[Tuple[int,int,int,Optional[float]]], ndigits: int = 3) -> str:
    """
    Hashes ONLY the true sequence (unpadded). Angle is quantized for RX/RZ.
    Each element is serialized as (gid, c, t, angle_q or 0).
    """
    parts = []
    for gid, c, t, ang in seq:
        if gid in ROT_GATES:
            parts.append((gid, c, t, quantize_angle(float(ang), ndigits)))
        else:
            parts.append((gid, c, t, 0.0))
    s = json.dumps(parts, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()

def load_dedupe_index(path: Optional[str]) -> set:
    if not path or not os.path.exists(path):
        return set()
    st = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            h = line.strip()
            if h:
                st.add(h)
    return st

def append_dedupe_index(path: Optional[str], hashes: List[str]) -> None:
    if not path:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for h in hashes:
            f.write(h + "\n")

# =========================
# 6) Single sample generation
# =========================
def sample_sequence() -> List[Tuple[int,int,int,Optional[float]]]:
    """
    Returns a list of (gate_id, control, target, angle_or_None)
    respecting all conventions.
    """
    L = sample_length()
    seq = []
    for _ in range(L):
        gid = sample_gate()
        if gid in ROT_GATES:  # RX/RZ (1-qubit, param)
            t = random.randint(0, 1)
            ang = sample_angle()
            seq.append((gid, 0, t, ang))
        elif gid == H_ID:     # H (1-qubit, no angle)
            t = random.randint(0, 1)
            seq.append((gid, 0, t, None))
        elif gid == GATE_ENCODING["CX"]:
            c = random.randint(0, 1)
            t = 1 - c
            seq.append((gid, c, t, None))
        elif gid == GATE_ENCODING["SWAP"]:
            a, b = 0, 1
            c, t = min(a, b), max(a, b)  # always (0,1)
            seq.append((gid, c, t, None))
        else:
            raise RuntimeError("Unhandled gate id")
    return seq

# =========================
# 7) Batch generation (unique)
# =========================
def generate_unique_batch(
    n_samples: int,
    dedupe_index_path: Optional[str] = None,
    ndigits_angle_hash: int = 3,
    return_masks: bool = True,
) -> Dict[str, torch.Tensor]:
    """
    Generate a batch of UNIQUE circuits (by deduped sequence).
    Returns tensors ready to save / train:
      - data: [N, 32]
      - gate_types, control_qubits, target_qubits: [N, 10] (long)
      - angles_sin_cos: [N, 10, 2] (float)
      - eos: [N, 10] (float 0/1)
      - lengths: [N] (long)
      - eos_pos: [N] (long), categorical position (length-1)
      - angle_mask, control_mask, target_mask: [N, 10] (bool) if return_masks
    """
    dedupe = load_dedupe_index(dedupe_index_path)
    accepted_hashes: List[str] = []

    unitary_list = []
    gate_types = []
    control_qubits = []
    target_qubits = []
    angles_sin_cos = []
    eos = []
    lengths = []
    eos_pos = []

    while len(unitary_list) < n_samples:
        seq = sample_sequence()
        h = seq_hash(seq, ndigits=ndigits_angle_hash)
        if h in dedupe:
            continue  # duplicate, resample
        # simulate unitary
        qc = build_qiskit_circuit(seq)
        U = Operator(qc).data  # (4x4) complex
        vec32 = unitary_to_vec32(U)

        # pack labels with padding to MAX_GATES
        T = MAX_GATES
        g_t = np.zeros((T,), dtype=np.int64)
        c_t = np.zeros((T,), dtype=np.int64)
        t_t = np.zeros((T,), dtype=np.int64)
        ang = np.zeros((T, 2), dtype=np.float32)
        eos_steps = np.zeros((T,), dtype=np.float32)

        L = len(seq)
        for i, (gid, c, t, a) in enumerate(seq):
            g_t[i] = gid
            if gid in ROT_GATES or gid == H_ID:
                c_t[i] = 0
                t_t[i] = t
                if gid in ROT_GATES:
                    ang[i, 0] = np.sin(a)
                    ang[i, 1] = np.cos(a)
                else:  # H
                    ang[i, 0] = 0.0
                    ang[i, 1] = 1.0
            elif gid == GATE_ENCODING["CX"]:
                c_t[i] = c
                t_t[i] = t
                ang[i, :] = [0.0, 1.0]
            elif gid == GATE_ENCODING["SWAP"]:
                c_t[i] = c  # 0
                t_t[i] = t  # 1
                ang[i, :] = [0.0, 1.0]
            else:
                raise RuntimeError("Unhandled gate id")

        # EOS per-step: set at position L if L < T
        if L < T:
            eos_steps[L] = 1.0
        # categorical EOS = L-1 (0-indexed last true gate)
        eos_idx = L - 1

        # store
        unitary_list.append(vec32)
        gate_types.append(g_t)
        control_qubits.append(c_t)
        target_qubits.append(t_t)
        angles_sin_cos.append(ang)
        eos.append(eos_steps)
        lengths.append(L)
        eos_pos.append(eos_idx)
        accepted_hashes.append(h)
        dedupe.add(h)

    # persist new hashes
    append_dedupe_index(dedupe_index_path, accepted_hashes)

    # convert to tensors
    data = torch.from_numpy(np.stack(unitary_list, axis=0))               # [N, 32]
    gate_types = torch.from_numpy(np.stack(gate_types, axis=0))           # [N, T]
    control_qubits = torch.from_numpy(np.stack(control_qubits, axis=0))   # [N, T]
    target_qubits = torch.from_numpy(np.stack(target_qubits, axis=0))     # [N, T]
    angles_sin_cos = torch.from_numpy(np.stack(angles_sin_cos, axis=0))   # [N, T, 2]
    eos = torch.from_numpy(np.stack(eos, axis=0))                         # [N, T], float
    lengths = torch.tensor(lengths, dtype=torch.long)                      # [N]
    eos_pos = torch.tensor(eos_pos, dtype=torch.long)                      # [N]

    out = {
        "data": data.float(),
        "gate_types": gate_types.long(),
        "control_qubits": control_qubits.long(),
        "target_qubits": target_qubits.long(),
        "angles_sin_cos": angles_sin_cos.float(),
        "eos": eos.float(),
        "lengths": lengths.long(),
        "eos_pos": eos_pos.long(),  # for categorical EOS training
    }

    if return_masks:
        angle_mask = (gate_types == GATE_ENCODING["RX"]) | (gate_types == GATE_ENCODING["RZ"])
        one_qubit_mask = (gate_types == GATE_ENCODING["RX"]) | (gate_types == GATE_ENCODING["RZ"]) | (gate_types == H_ID)
        control_mask = ~one_qubit_mask  # control only for 2-qubit gates
        target_mask  = torch.ones_like(control_mask, dtype=torch.bool)  # target for all, but we may ignore for padding if desired

        out.update({
            "angle_mask": angle_mask,          # compute angle loss where True
            "control_mask": control_mask,      # compute control loss where True
            "target_mask": target_mask,        # usually all True; keep for symmetry
        })

    return out

# =========================
# 8) Shard writer
# =========================
def save_shard(
    tensors: Dict[str, torch.Tensor],
    out_path: str,
):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.save(tensors, out_path)

# =========================
# 9) CLI-ish example
# =========================
if __name__ == "__main__":
    random.seed(42)
    np.random.seed(42)

    N = 5000  # small pilot; scale later
    DEDUPE_INDEX = "./dedupe_indices/2q_rx_rz_cx_h_swap_unique.txt"
    OUT = "./shards/2q_varlen_max10_RX_RZ_CX_H_SWAP_50k.pt"

    tensors = generate_unique_batch(
        n_samples=N,
        dedupe_index_path=DEDUPE_INDEX,
        ndigits_angle_hash=3,
        return_masks=True,
    )
    save_shard(tensors, OUT)
    print(f"Saved: {OUT}")
    print({k: tuple(v.shape) if isinstance(v, torch.Tensor) else type(v) for k,v in tensors.items()})
