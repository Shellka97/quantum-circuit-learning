# -*- coding: utf-8 -*-
"""
Variable-length 2-qubit dataset generator (≤10 gates) using gate set:
RX, RZ, CX, H, SWAP.

Enhanced version with proper model alignment, loss masking, and EOS handling.
Follows the comprehensive plan for optimal training data generation.

- Unitary input shape: [N, 32] (real[16] || imag[16])
- Labels per step (T=10): gate_type, control, target, angle_sin_cos, per-step EOS
- Categorical EOS position (length-1) for sequence end prediction
- Comprehensive loss masks: angle_mask, control_mask, target_mask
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
# 1) Gate set & constants (UPDATED)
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
    """Snap to nearby special angles to help learning/dedupe."""
    specials = [0.0, 0.5*np.pi, np.pi, -0.5*np.pi, -np.pi]
    for s in specials:
        if abs(wrap_to_pi(theta - s)) < eps:
            return s
    return theta

# =========================
# 3) Enhanced circuit sampling
# =========================
def sample_length() -> int:
    """Enhanced length distribution biased toward 3-7 gates."""
    buckets = [(1,2,0.10), (3,5,0.40), (6,8,0.35), (9,10,0.15)]
    r = random.random()
    cum = 0.0
    for lo, hi, p in buckets:
        cum += p
        if r <= cum:
            return random.randint(lo, hi)
    return random.randint(3,7)

def sample_gate() -> int:
    """Uniform over the 5 gates."""
    return random.randint(0, 4)

def sample_angle() -> float:
    """Enhanced angle sampling with more structure."""
    if random.random() < 0.6:  # Increased structured angles
        k = random.choice([-4,-3,-2,-1,0,1,2,3,4])
        theta = k * (np.pi/4)
    else:
        theta = random.random() * 2 * np.pi  # uniform [0, 2π)
    return maybe_snap_to_grid(theta, eps=1e-3)

# =========================
# 4) Apply gates in Qiskit
# =========================
def build_qiskit_circuit(seq: List[Tuple[int,int,int,Optional[float]]]) -> QuantumCircuit:
    """
    seq = list of (gate_id, control, target, angle_or_None)
    Updated conventions:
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

def remove_global_phase(U: np.ndarray) -> np.ndarray:
    """Remove global phase to make unitaries phase-invariant.
    
    Makes the first non-zero element real and positive for canonical form.
    This ensures physically equivalent circuits have identical representations.
    """
    U = U.copy()  # Don't modify original
    
    # Find first non-zero element as reference
    flat_U = U.flatten()
    nonzero_mask = np.abs(flat_U) > 1e-12
    if not np.any(nonzero_mask):
        return U  # Zero matrix (shouldn't happen for valid unitaries)
    
    first_nonzero_idx = np.argmax(nonzero_mask)
    ref_element = flat_U[first_nonzero_idx]
    
    # Extract and remove global phase
    global_phase = np.angle(ref_element)
    U_canonical = U * np.exp(-1j * global_phase)
    
    # Verify unitary property is preserved
    if not np.allclose(U_canonical @ U_canonical.conj().T, np.eye(U.shape[0]), atol=1e-10):
        print(f"Warning: Phase removal may have corrupted unitary property")
    
    return U_canonical

def unitary_to_vec32(U: np.ndarray) -> np.ndarray:
    """Flatten 2-qubit unitary into length-32 real vector (real || imag)."""
    real = np.real(U).reshape(-1).astype(np.float32)
    imag = np.imag(U).reshape(-1).astype(np.float32)
    return np.concatenate([real, imag], axis=0)  # (32,)

# =========================
# 5) Enhanced dedup hashing
# =========================
def seq_hash(seq: List[Tuple[int,int,int,Optional[float]]], ndigits: int = 3) -> str:
    """
    Enhanced hashing for 
    the updated gate set.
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
# 6) Enhanced sequence generation with validation
# =========================
def sample_sequence() -> List[Tuple[int,int,int,Optional[float]]]:
    """
    Enhanced sequence generation following plan conventions.
    Returns a list of (gate_id, control, target, angle_or_None)
    with proper validation checks.
    """
    L = sample_length()
    seq = []
    for _ in range(L):
        gid = sample_gate()
        if gid in ROT_GATES:  # RX/RZ (1-qubit, param)
            t = random.randint(0, 1)
            ang = sample_angle()
            seq.append((gid, 0, t, ang))  # control=0 by convention
        elif gid == H_ID:     # H (1-qubit, no angle)
            t = random.randint(0, 1)
            seq.append((gid, 0, t, None))  # control=0 by convention
        elif gid == GATE_ENCODING["CX"]:
            c = random.randint(0, 1)
            t = 1 - c  # ensure control != target
            seq.append((gid, c, t, None))
        elif gid == GATE_ENCODING["SWAP"]:
            # Always canonical ordering (0,1)
            c, t = 0, 1
            seq.append((gid, c, t, None))
        else:
            raise RuntimeError("Unhandled gate id")
    
    # Validation checks
    for gid, c, t, ang in seq:
        if gid == GATE_ENCODING["CX"]:
            assert c != t, f"CX gate has control=target={c}"
        if gid == GATE_ENCODING["SWAP"]:
            assert c < t, f"SWAP gate not ordered: ({c},{t})"
        if gid in ROT_GATES or gid == H_ID:
            assert c == 0, f"1-qubit gate {gid} has control={c}, should be 0"
    
    return seq

# =========================
# 7) Enhanced batch generation with comprehensive labeling
# =========================
def generate_unique_batch(
    n_samples: int,
    dedupe_index_path: Optional[str] = None,
    ndigits_angle_hash: int = 3,
    return_masks: bool = True,
    pilot_mode: bool = False,
) -> Dict[str, torch.Tensor]:
    """
    Generate a batch of UNIQUE circuits following the comprehensive plan.
    Returns tensors perfectly aligned with model heads:
      - data: [N, 32] (unitary vectors)
      - gate_types: [N, 10] (long) - gate IDs
      - control_qubits: [N, 10] (long) - control qubit indices  
      - target_qubits: [N, 10] (long) - target qubit indices
      - angles_sin_cos: [N, 10, 2] (float) - [sin(θ), cos(θ)]
      - eos: [N, 10] (float) - per-step EOS markers
      - lengths: [N] (long) - actual sequence lengths
      - eos_pos: [N] (long) - categorical EOS position (length-1)
      
    If return_masks=True, also returns:
      - angle_mask: [N, 10] (bool) - True for RX/RZ gates
      - control_mask: [N, 10] (bool) - True for CX/SWAP gates  
      - target_mask: [N, 10] (bool) - True for all gates (padding handled by lengths)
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

    generated_count = 0
    duplicate_count = 0
    
    while len(unitary_list) < n_samples:
        seq = sample_sequence()
        h = seq_hash(seq, ndigits=ndigits_angle_hash)
        
        if h in dedupe:
            duplicate_count += 1
            continue  # duplicate, resample
            
        generated_count += 1
        
        # simulate unitary with validation
        try:
            qc = build_qiskit_circuit(seq)
            U = Operator(qc).data  # (4x4) complex
            
            # Remove global phase for canonical representation
            U = remove_global_phase(U)
            vec32 = unitary_to_vec32(U)
            
            # Validate unitary properties
            if not np.allclose(U @ U.conj().T, np.eye(4), atol=1e-10):
                print(f"Warning: Non-unitary matrix detected, skipping...")
                continue
                
        except Exception as e:
            print(f"Error building circuit: {e}, skipping...")
            continue

        # Pack labels with padding to MAX_GATES following plan specifications
        T = MAX_GATES
        g_t = np.zeros((T,), dtype=np.int64)
        c_t = np.zeros((T,), dtype=np.int64)
        t_t = np.zeros((T,), dtype=np.int64)
        ang = np.zeros((T, 2), dtype=np.float32)
        eos_steps = np.zeros((T,), dtype=np.float32)

        L = len(seq)
        for i, (gid, c, t, a) in enumerate(seq):
            g_t[i] = gid
            c_t[i] = c
            t_t[i] = t
            
            if gid in ROT_GATES:
                # RX/RZ: store sin/cos of angle
                ang[i, 0] = np.sin(a)
                ang[i, 1] = np.cos(a)
            else:
                # H/CX/SWAP: use [0,1] (corresponds to θ=0)
                ang[i, 0] = 0.0
                ang[i, 1] = 1.0

        # EOS per-step: set at position L if L < T (following plan)
        if L < T:
            eos_steps[L] = 1.0
            
        # Categorical EOS = L-1 (0-indexed last true gate)
        eos_idx = L - 1

        # Padding (t >= L): use plan specifications
        for i in range(L, T):
            g_t[i] = 0  # RX placeholder (masked in loss)
            c_t[i] = 0
            t_t[i] = 0
            ang[i, 0] = 0.0
            ang[i, 1] = 1.0
            eos_steps[i] = 0.0

        # Store results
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
        
        if pilot_mode and len(unitary_list) % 1000 == 0:
            print(f"Generated {len(unitary_list)}/{n_samples}, duplicates: {duplicate_count}")

    # Persist new hashes
    append_dedupe_index(dedupe_index_path, accepted_hashes)

    # Convert to tensors
    data = torch.from_numpy(np.stack(unitary_list, axis=0)).float()               # [N, 32]
    gate_types = torch.from_numpy(np.stack(gate_types, axis=0)).long()            # [N, T]
    control_qubits = torch.from_numpy(np.stack(control_qubits, axis=0)).long()    # [N, T]
    target_qubits = torch.from_numpy(np.stack(target_qubits, axis=0)).long()      # [N, T]
    angles_sin_cos = torch.from_numpy(np.stack(angles_sin_cos, axis=0)).float()   # [N, T, 2]
    eos = torch.from_numpy(np.stack(eos, axis=0)).float()                         # [N, T]
    lengths = torch.tensor(lengths, dtype=torch.long)                             # [N]
    eos_pos = torch.tensor(eos_pos, dtype=torch.long)                             # [N]

    out = {
        "data": data,
        "gate_types": gate_types,
        "control_qubits": control_qubits,
        "target_qubits": target_qubits,
        "angles_sin_cos": angles_sin_cos,
        "eos": eos,
        "lengths": lengths,
        "eos_pos": eos_pos,
    }

    if return_masks:
        # Comprehensive loss masks following plan
        angle_mask = (gate_types == GATE_ENCODING["RX"]) | (gate_types == GATE_ENCODING["RZ"])
        control_mask = (gate_types == GATE_ENCODING["CX"]) | (gate_types == GATE_ENCODING["SWAP"])
        target_mask = torch.ones_like(gate_types, dtype=torch.bool)  # All gates have targets

        out.update({
            "angle_mask": angle_mask,      # compute angle loss only for RX/RZ
            "control_mask": control_mask,  # compute control loss only for CX/SWAP
            "target_mask": target_mask,    # compute target loss for all (padding handled by lengths)
        })
    
    print(f"\nGeneration complete:")
    print(f"  Generated samples: {generated_count}")  
    print(f"  Accepted unique: {len(unitary_list)}")
    print(f"  Duplicates rejected: {duplicate_count}")
    print(f"  Success rate: {len(unitary_list)/generated_count:.2%}")

    return out

# =========================
# 8) Shard writer with validation
# =========================
def save_shard(
    tensors: Dict[str, torch.Tensor],
    out_path: str,
    validate: bool = True,
):
    """Save tensor shard with optional validation."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    
    if validate:
        # Basic validation checks
        N = tensors["data"].shape[0]
        assert tensors["gate_types"].shape == (N, MAX_GATES)
        assert tensors["control_qubits"].shape == (N, MAX_GATES) 
        assert tensors["target_qubits"].shape == (N, MAX_GATES)
        assert tensors["angles_sin_cos"].shape == (N, MAX_GATES, 2)
        assert tensors["eos"].shape == (N, MAX_GATES)
        assert tensors["lengths"].shape == (N,)
        assert tensors["eos_pos"].shape == (N,)
        
        if "angle_mask" in tensors:
            assert tensors["angle_mask"].shape == (N, MAX_GATES)
            assert tensors["control_mask"].shape == (N, MAX_GATES)
            assert tensors["target_mask"].shape == (N, MAX_GATES)
            
        print(f"Validation passed for {N} samples")
    
    torch.save(tensors, out_path)

def generate_pilot_dataset(n_samples: int = 5000):
    """Generate small pilot dataset for testing."""
    print("Generating pilot dataset...")
    DEDUPE_INDEX = "./dedupe_indices/2q_rx_rz_cx_h_swap_pilot_Phase-invariant.txt"
    OUT = "./shards/2q_varlen_max10_RX_RZ_CX_H_SWAP_pilot_Phase-invariant_5k.pt"
    
    tensors = generate_unique_batch(
        n_samples=n_samples,
        dedupe_index_path=DEDUPE_INDEX,
        ndigits_angle_hash=3,
        return_masks=True,
        pilot_mode=True,
    )
    
    save_shard(tensors, OUT, validate=True)
    print(f"\nPilot dataset saved: {OUT}")
    print("Tensor shapes:")
    for k, v in tensors.items():
        if isinstance(v, torch.Tensor):
            print(f"  {k}: {tuple(v.shape)} ({v.dtype})")
    return tensors

def generate_full_dataset(n_samples: int = 500000, shard_size: int = 50000):
    """Generate full dataset with sharding."""
    print(f"Generating full dataset: {n_samples} samples in shards of {shard_size}")
    
    DEDUPE_INDEX = "./dedupe_indices/2q_rx_rz_cx_h_swap_full.txt"
    
    total_generated = 0
    shard_idx = 0
    
    while total_generated < n_samples:
        remaining = n_samples - total_generated
        current_shard_size = min(shard_size, remaining)
        
        print(f"\nGenerating shard {shard_idx+1} ({current_shard_size} samples)...")
        
        tensors = generate_unique_batch(
            n_samples=current_shard_size,
            dedupe_index_path=DEDUPE_INDEX,
            ndigits_angle_hash=3,
            return_masks=True,
            pilot_mode=False,
        )
        
        OUT = f"./shards/2q_varlen_max10_RX_RZ_CX_H_SWAP_shard_{shard_idx:03d}.pt"
        save_shard(tensors, OUT, validate=True)
        
        total_generated += current_shard_size
        shard_idx += 1
        
        print(f"Shard {shard_idx} saved: {OUT}")
        print(f"Progress: {total_generated}/{n_samples} ({total_generated/n_samples:.1%})")
    
    print(f"\nFull dataset generation complete!")
    print(f"Total samples: {total_generated}")
    print(f"Total shards: {shard_idx}")

# =========================
# 9) CLI interface
# =========================
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate variable-length quantum circuit dataset")
    parser.add_argument("--mode", choices=["pilot", "full"], default="pilot", 
                       help="Generation mode: pilot (5k) or full (500k)")
    parser.add_argument("--samples", type=int, help="Number of samples (overrides mode default)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    
    args = parser.parse_args()
    
    # Set seeds for reproducibility
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    if args.mode == "pilot":
        n_samples = args.samples if args.samples else 5000
        generate_pilot_dataset(n_samples)
    else:  # full
        n_samples = args.samples if args.samples else 500000
        generate_full_dataset(n_samples)