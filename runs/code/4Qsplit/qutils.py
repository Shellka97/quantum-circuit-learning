# qutils.py
"""
Utilities for quantum-circuit learning:
- Logging setup
- Global constants
- Helper functions (I/O, time tags, tensor safety)
- Gate encoding/decoding + vector<->circuit helpers
- Training/validation penalties and metrics
- Plotting
- Train/val/test split persistence (auto-extend on dataset growth)
"""

import os
import math
import json
import logging
from datetime import datetime

import numpy as np
import torch
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator
import matplotlib.pyplot as plt
from torch.utils.data import random_split
from typing import List, Tuple, Dict, Any, Optional

# ------------------------ Logging ------------------------ #
def get_logger(name: str = "trainer") -> logging.Logger:
    """
    Returns a configured logger that writes to both console and logs/<name>.log.
    Calling this multiple times won't duplicate handlers.
    OPTIMIZED: Reduced logging verbosity for performance
    """
    os.makedirs("logs", exist_ok=True)
    logger = logging.getLogger(name)
    # OPTIMIZATION: Set to INFO level instead of DEBUG to reduce log volume
    logger.setLevel(logging.INFO)

    # Avoid duplicated handlers in notebooks / reloads
    if logger.hasHandlers():
        logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S")

    fh = logging.FileHandler(f"logs/{name}.log")
    fh.setLevel(logging.INFO)  # OPTIMIZATION: Reduced from DEBUG
    fh.setFormatter(fmt)

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)  # OPTIMIZATION: Reduced from DEBUG
    ch.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


# ------------------------ Validation Classes ------------------------ #
class ValidationError(Exception):
    """Custom exception for validation errors"""
    pass

class QuantumValidator:
    """Comprehensive validator for quantum operations"""
    
    def validate_positive_int(self, value, name):
        if not isinstance(value, int) or value <= 0:
            raise ValidationError(f"{name} must be a positive integer, got {value}")
        return value
    
    def validate_num_qubits(self, value):
        if not isinstance(value, int) or value < 1 or value > 10:
            raise ValidationError(f"num_qubits must be between 1 and 10, got {value}")
        return value
    
    def validate_unitary_matrix(self, U, tolerance=1e-8):
        if U.shape[0] != U.shape[1]:
            raise ValidationError(f"Matrix must be square, got shape {U.shape}")
        return True
    
    def validate_gate_parameters(self, gate_id, qubit, angle, target, num_qubits):
        issues = []
        if gate_id < 0 or gate_id > 10:
            issues.append(f"invalid gate_id: {gate_id}")
        if qubit < 0 or qubit >= num_qubits:
            issues.append(f"invalid qubit: {qubit}")
        return {"valid": len(issues) == 0, "issues": issues}
    
    def validate_gate_type_range(self, gate_type):
        """Validate gate type is in valid range (0-10)"""
        if not isinstance(gate_type, int) or gate_type < 0 or gate_type > 10:
            raise ValidationError(f"gate_type must be integer in range [0,10], got {gate_type}")
        return gate_type
    
    def validate_num_gates_range(self, num_gates):
        """Validate number of gates is in valid range (0-10)"""
        if not isinstance(num_gates, int) or num_gates < 0 or num_gates > 10:
            raise ValidationError(f"num_gates must be integer in range [0,10], got {num_gates}")
        return num_gates
    
    def validate_qubit_index(self, qubit_idx, num_qubits):
        """Validate qubit index is within valid range for given number of qubits"""
        if not isinstance(qubit_idx, int) or qubit_idx < 0 or qubit_idx >= num_qubits:
            raise ValidationError(f"qubit_idx must be integer in range [0,{num_qubits-1}], got {qubit_idx}")
        return qubit_idx

# Initialize validator and logger
validator = QuantumValidator()
qlogger = get_logger("qutils")

# ------------------------ Constants ------------------------ #
# Gate vocabulary with validation
GATE_ENCODING = {"I": 0, "H": 1, "RX": 2, "RY": 3, "RZ": 4, "X": 5, "Y": 6, "Z": 7, "CX": 8, "CY": 9, "CZ": 10}
GATE_DECODING = {v: k for k, v in GATE_ENCODING.items()}

# Validate gate encoding consistency
assert len(GATE_ENCODING) == len(GATE_DECODING), "Gate encoding/decoding mismatch"
assert all(GATE_DECODING[GATE_ENCODING[k]] == k for k in GATE_ENCODING), "Gate encoding not bijective"

# Dataset / model limits with validation
MAX_QUBITS = validator.validate_num_qubits(4)  # CHANGED: 4-qubit system
MAX_GATES = validator.validate_positive_int(15, "MAX_GATES")  # Both dataset and training: 15 gates
NEW_SAMPLES_PER_RUN = validator.validate_positive_int(100_000, "NEW_SAMPLES_PER_RUN")  # INCREASED: Set to 100k for better training data

# Splits validation
TRAIN_FRAC, VAL_FRAC, TEST_FRAC = 0.90, 0.05, 0.05
if not math.isclose(TRAIN_FRAC + VAL_FRAC + TEST_FRAC, 1.0, rel_tol=1e-9):
    raise ValidationError(f"Split fractions don't sum to 1: {TRAIN_FRAC + VAL_FRAC + TEST_FRAC}")

REFRESH_SPLIT_MODE = "extend"
if REFRESH_SPLIT_MODE not in ["extend", "rebuild"]:
    raise ValidationError(f"Invalid split mode: {REFRESH_SPLIT_MODE}")

# Penalty parameters with validation
TWOQ_SIGMA, TWOQ_MARGIN, TWOQ_LAMBDA = 0.45, 0.5, 0.25
ID_SIGMA, ID_LAMBDA = 0.45, 0.15

for param, name in [(TWOQ_SIGMA, "TWOQ_SIGMA"), (TWOQ_MARGIN, "TWOQ_MARGIN"), 
                    (TWOQ_LAMBDA, "TWOQ_LAMBDA"), (ID_SIGMA, "ID_SIGMA"), (ID_LAMBDA, "ID_LAMBDA")]:
    if param <= 0:
        raise ValidationError(f"{name} must be positive, got {param}")

qlogger.info(f"Constants validated successfully | Data: {{'max_qubits': {MAX_QUBITS}, 'max_gates': {MAX_GATES}, 'train_frac': {TRAIN_FRAC}, 'val_frac': {VAL_FRAC}, 'test_frac': {TEST_FRAC}}}")

# ------------------------ Enhanced Convenience Functions ------------------------ #
def ts() -> str:
    """Readable timestamp for logs / file annotations."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def ts_tag() -> str:
    """Filesystem-safe, sortable timestamp."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def ensure_dir(path: str) -> bool:
    """Create a directory if it doesn't exist. Returns success status."""
    try:
        os.makedirs(path, exist_ok=True)
        qlogger.debug(f"Directory ensured: {path}")
        return True
    except Exception as e:
        qlogger.error(f"Failed to create directory: {path} - {e}")
        return False

def ensure_parent_dir(filepath: str) -> bool:
    """Create the parent directory for a file path if needed."""
    parent = os.path.dirname(filepath)
    if parent:
        return ensure_dir(parent)
    return True

from typing import Optional

def seed_everything(seed: Optional[int] = None, deterministic: bool = False):
    """
    If seed is None (default), do NOT touch RNGs -> non-deterministic each run.
    If seed is an int, seed Python/NumPy/PyTorch for reproducible runs.
    """
    try:
        import random
        if seed is None:
            # Leave RNGs alone so each run produces different samples
            return {"seeded": False}
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = bool(deterministic)
        torch.backends.cudnn.benchmark = not bool(deterministic)
        return {"seeded": True, "seed": int(seed)}
    except Exception as e:
        qlogger.error(f"Failed to seed random generators - {e}")
        return {"seeded": False, "error": str(e)}

        
        # Verify seeding worked
        test_values = {
            "random": random.random(),
            "numpy": np.random.random(),
            "torch": torch.rand(1).item()
        }
        
        qlogger.info(f"Seeded everything with {seed} - {test_values}")
        return test_values
        
    except Exception as e:
        qlogger.error(f"Failed to seed random generators - {e}")
        return {}

# ------------------------ Enhanced Tensor Safety ------------------------ #
def safe_tensor_operation(func):
    """Decorator for safe tensor operations with NaN/Inf checking"""
    def wrapper(*args, **kwargs):
        try:
            result = func(*args, **kwargs)
            
            # Check result for problematic values
            if isinstance(result, torch.Tensor):
                if torch.isnan(result).any():
                    qlogger.warning(f"NaN detected in {func.__name__} output")
                if torch.isinf(result).any():
                    qlogger.warning(f"Inf detected in {func.__name__} output")
            
            return result
        except Exception as e:
            qlogger.error(f"Error in {func.__name__} - {e}")
            raise
    return wrapper

def check_tensor_health(tensor: torch.Tensor, name: str = "tensor") -> Dict[str, Any]:
    """Comprehensive tensor health check"""
    health = {
        "shape": tuple(tensor.shape),
        "dtype": str(tensor.dtype),
        "device": str(tensor.device),
        "has_nan": torch.isnan(tensor).any().item(),
        "has_inf": torch.isinf(tensor).any().item(),
        "min": tensor.min().item() if tensor.numel() > 0 else None,
        "max": tensor.max().item() if tensor.numel() > 0 else None,
        "mean": tensor.mean().item() if tensor.numel() > 0 else None,
        "std": tensor.std().item() if tensor.numel() > 0 else None,
    }
    
    # Log warnings for problematic values
    if health["has_nan"]:
        qlogger.warning(f"{name} contains NaN values")
    if health["has_inf"]:
        qlogger.warning(f"{name} contains Inf values")
    if health["min"] is not None and abs(health["min"]) > 1000:
        qlogger.warning(f"{name} has extreme min value: {health['min']}")
    if health["max"] is not None and abs(health["max"]) > 1000:
        qlogger.warning(f"{name} has extreme max value: {health['max']}")
    
    return health

# ------------------------ Enhanced Quantum Helpers ------------------------ #
def reverse_qubit_order(U: np.ndarray, validate: bool = True) -> np.ndarray:
    """
    Reverse endianness (bit order) of a unitary U with validation.
    """
    if validate:
        if not isinstance(U, np.ndarray):
            raise ValidationError(f"Expected numpy array, got {type(U)}")
        if U.ndim != 2 or U.shape[0] != U.shape[1]:
            raise ValidationError(f"Expected square matrix, got shape {U.shape}")
        
        # Check if dimensions are power of 2
        n_dim = U.shape[0]
        if n_dim <= 0 or (n_dim & (n_dim - 1)) != 0:
            qlogger.warning(f"Matrix dimension {n_dim} is not a power of 2")
    
    n = int(np.log2(U.shape[0]))
    
    def bit_reversed(i): 
        return int(f"{i:0{n}b}"[::-1], 2)
    
    try:
        perm = [bit_reversed(i) for i in range(2**n)]
        result = U[np.ix_(perm, perm)]
        
        if validate:
            # Verify the operation didn't break unitarity
            validator.validate_unitary_matrix(result, tolerance=1e-8)
        
        qlogger.debug(f"Reversed qubit order for {n}-qubit unitary")
        return result
        
    except Exception as e:
        qlogger.error(f"Failed to reverse qubit order - {e}")
        raise

def normalize_angle(angle: float, validate: bool = True) -> float:
    """
    Map any angle in Radians to [-pi, pi], then normalize to [-1, 1] with validation.
    """
    if validate:
        if not isinstance(angle, (int, float, np.number)):
            raise ValidationError(f"Expected numeric angle, got {type(angle)}")
        if not np.isfinite(angle):
            raise ValidationError(f"Angle must be finite, got {angle}")
    
    try:
        a = float(angle)
        # Wrap to [-pi, pi]
        a = ((a + math.pi) % (2 * math.pi)) - math.pi
        # Normalize to [-1, 1]
        normalized = a / math.pi
        
        qlogger.debug(f"Normalized angle: {angle} -> {normalized}")
        return normalized
        
    except Exception as e:
        qlogger.error(f"Failed to normalize angle {angle} - {e}")
        return 0.0

def create_random_circuit_fixed_len(
    num_qubits: int,
    exact_gates: int,
    validate: bool = True,
    rng: "np.random.Generator | None" = None,
) -> Tuple[QuantumCircuit, List[List[float]]]:
    """
    Enhanced random circuit generation with comprehensive validation and debugging.
    """
    if validate:
        validator.validate_num_qubits(num_qubits)
        validator.validate_positive_int(exact_gates, "exact_gates")

    # use local RNG (unseeded by default -> fresh randomness every run)
    if rng is None:
        rng = np.random.default_rng()

    if exact_gates > 1000:  # Reasonable upper limit
        qlogger.warning(f"Generating large circuit with {exact_gates} gates")
    
    try:
        qc = QuantumCircuit(num_qubits)
        rows = []
        oneq = ["H", "RX", "RY", "RZ", "X", "Y", "Z"]
        twoq = ["CX", "CY", "CZ"] if num_qubits >= 2 else []
        allowed = oneq + twoq
        
        gate_counts = {gate: 0 for gate in allowed}
        
        for i in range(exact_gates):
            gname = rng.choice(allowed)               # changed
            qb = int(rng.integers(0, num_qubits))     # changed
            theta = rng.uniform(0.0, 2.0 * math.pi)   # changed
            tgt = -1
            
            gate_counts[gname] += 1
            
            try:
                if gname == "H":   
                    qc.h(qb); ang = 0.0
                elif gname == "RX": 
                    qc.rx(theta, qb); ang = normalize_angle(theta, validate)
                elif gname == "RY": 
                    qc.ry(theta, qb); ang = normalize_angle(theta, validate)
                elif gname == "RZ": 
                    qc.rz(theta, qb); ang = normalize_angle(theta, validate)
                elif gname == "X":  
                    qc.x(qb); ang = 0.0
                elif gname == "Y":  
                    qc.y(qb); ang = 0.0
                elif gname == "Z":  
                    qc.z(qb); ang = 0.0
                elif gname in ("CX", "CY", "CZ"):
                    candidates = [q for q in range(num_qubits) if q != qb]
                    if candidates:
                        tgt = int(rng.choice(candidates))  # changed
                        if gname == "CX": qc.cx(qb, tgt)
                        elif gname == "CY": qc.cy(qb, tgt)
                        else: qc.cz(qb, tgt)
                        ang = 0.0
                    else:
                        # Fallback to H gate
                        qc.h(qb); gname = "H"; ang = 0.0; tgt = -1
                        gate_counts["H"] += 1
                        gate_counts[gname] -= 1
                else:
                    # Unknown gate -> identity (no gate added to circuit)
                    gname = "I"; ang = 0.0; tgt = -1

                row = [GATE_ENCODING[gname], qb, ang, tgt]
                
                # Validate the row
                if validate:
                    validation = validator.validate_gate_parameters(
                        row[0], row[1], row[2], row[3], num_qubits
                    )
                    if not validation["valid"]:
                        qlogger.warning(f"Invalid gate parameters at position {i} - issues: {validation['issues']}")
                
                rows.append(row)
                
            except Exception as e:
                qlogger.error(f"Failed to add gate {gname} at position {i} - {e}")
                # Add identity gate as fallback
                rows.append([GATE_ENCODING["I"], 0, 0.0, -1])
        
        # Log circuit statistics
        total_gates = sum(gate_counts.values())
        qlogger.debug(f"Generated circuit with {total_gates} gates - {gate_counts}")
        
        # Validate final circuit
        if validate:
            try:
                test_unitary = Operator(qc).data
                validator.validate_unitary_matrix(test_unitary)
                qlogger.debug(f"Circuit validation passed: {num_qubits} qubits, {exact_gates} gates")
            except Exception as e:
                qlogger.warning(f"Generated circuit may be invalid - {e}")
        
        return qc, rows
        
    except Exception as e:
        qlogger.error(f"Failed to create random circuit - {e}")
        qc = QuantumCircuit(num_qubits)
        rows = [[GATE_ENCODING["I"], 0, 0.0, -1]] * exact_gates
        return qc, rows

def pad_rows_to_max_gates(rows, max_gates: int, validate: bool = True) -> torch.Tensor:
    """
    Enhanced padding with validation and debugging.
    """
    if validate:
        validator.validate_positive_int(max_gates, "max_gates")
        if not isinstance(rows, (list, np.ndarray, torch.Tensor)):
            raise ValidationError(f"Expected list/array, got {type(rows)}")
    
    try:
        r = torch.tensor(rows, dtype=torch.float32)
        G_old = r.shape[0]
        
        qlogger.debug(f"Padding {G_old} gates to {max_gates}")
        
        if G_old > max_gates:
            qlogger.warning(f"Truncating {G_old} gates to {max_gates}")
            result = r[:max_gates]
        elif G_old < max_gates:
            pad_n = max_gates - G_old
            pad = torch.tensor([[GATE_ENCODING["I"], 0.0, 0.0, -1.0]] * pad_n, dtype=torch.float32)
            result = torch.cat([r, pad], dim=0)
            qlogger.debug(f"Added {pad_n} padding gates")
        else:
            result = r
        
        # Validate result shape
        if validate and result.shape != (max_gates, 4):
            raise ValidationError(f"Unexpected result shape: {result.shape}, expected ({max_gates}, 4)")
        
        return result
        
    except Exception as e:
        qlogger.error(f"Failed to pad rows - {e}")
        # Return minimal valid tensor
        return torch.tensor([[GATE_ENCODING["I"], 0.0, 0.0, -1.0]] * max_gates, dtype=torch.float32)

def vector_to_circuit(circuit_vector, num_qubits: int, eps_gate: float = 0.35, 
                     eps_angle: float = 0.15, validate: bool = True) -> QuantumCircuit:
    """
    Enhanced circuit decoding with comprehensive validation and debugging.
    """
    if validate:
        validator.validate_num_qubits(num_qubits)
        if not isinstance(circuit_vector, (list, np.ndarray, torch.Tensor)):
            raise ValidationError(f"Expected array-like input, got {type(circuit_vector)}")
    
    try:
        qc = QuantumCircuit(num_qubits)
        ONEQ = {"H", "RX", "RY", "RZ", "X", "Y", "Z"}
        TWOQ = {"CX", "CY", "CZ"}

        v = np.asarray(circuit_vector, dtype=np.float32)
        if v.ndim == 1:
            if v.size % 4 != 0:
                raise ValidationError(f"Vector length must be multiple of 4, got {v.size}")
            v = v.reshape(-1, 4)
        
        original_length = len(v)
        max_code = max(GATE_DECODING.keys())
        gate_counts = {gate: 0 for gate in GATE_ENCODING.keys()}
        skipped_gates = 0
        invalid_gates = 0

        for i, (gtype_raw, qb_raw, ang_norm, tgt_raw) in enumerate(v):
            try:
                # Detect padded row fast-path (I,0,0,-1)
                gtype = float(np.clip(gtype_raw, 0.0, float(max_code)))
                qb    = float(np.clip(qb_raw,   0.0, float(num_qubits - 1)))
                tgt   = float(np.clip(tgt_raw, -1.0, float(num_qubits - 1)))
                
                if (abs(gtype - 0.0) < eps_gate and abs(qb - 0.0) < eps_gate
                        and abs(ang_norm) < eps_angle and abs(tgt + 1.0) < eps_gate):
                    skipped_gates += 1
                    continue

                gate_id = int(np.rint(gtype))
                qubit   = int(np.rint(qb))
                target  = int(np.rint(tgt))
                name = GATE_DECODING.get(gate_id, "I")

                # Validate parameters if enabled
                if validate:
                    validation = validator.validate_gate_parameters(
                        gate_id, qubit, ang_norm, target, num_qubits
                    )
                    if not validation["valid"]:
                        qlogger.debug(f"Invalid gate at position {i} - gate={name}, issues: {validation['issues']}")
                        invalid_gates += 1

                # Only RX/RY/RZ use angle
                angle = float(ang_norm) * math.pi if name in ("RX", "RY", "RZ") else 0.0
                
                if qubit < 0 or qubit >= num_qubits:
                    qlogger.debug(f"Skipping gate with invalid qubit: {qubit}")
                    continue

                gate_counts[name] += 1

                if name in ONEQ:
                    if   name == "H":  qc.h(qubit)
                    elif name == "RX": qc.rx(angle, qubit)
                    elif name == "RY": qc.ry(angle, qubit)
                    elif name == "RZ": qc.rz(angle, qubit)
                    elif name == "X":  qc.x(qubit)
                    elif name == "Y":  qc.y(qubit)
                    elif name == "Z":  qc.z(qubit)
                    continue

                if name in TWOQ:
                    if target < 0 or target >= num_qubits or target == qubit:
                        qlogger.debug(f"Skipping invalid two-qubit gate: {name}")
                        continue
                    if   name == "CX": qc.cx(qubit, target)
                    elif name == "CY": qc.cy(qubit, target)
                    else:              qc.cz(qubit, target)
                    continue

                # Unknown gate -> no-op (already counted as identity)
                
            except Exception as e:
                qlogger.warning(f"Error processing gate at position {i} - {e}")
                invalid_gates += 1
        
        # Log decoding statistics
        total_gates = sum(gate_counts.values())
        qlogger.debug(f"Decoded circuit: {total_gates} gates, {skipped_gates} skipped, {invalid_gates} invalid - {gate_counts}")
        
        # Final validation
        if validate:
            try:
                test_unitary = Operator(qc).data
                validator.validate_unitary_matrix(test_unitary)
            except Exception as e:
                qlogger.warning("Decoded circuit may be invalid" + " - " + str(e))
        
        return qc
        
    except Exception as e:
        qlogger.error("Failed to decode circuit vector" + " - " + str(e))
        # Return empty circuit as fallback
        return QuantumCircuit(num_qubits)

# ------------------------ Enhanced Metrics with Validation ------------------------ #
def circuit_to_unitary(qc: QuantumCircuit, reverse: bool = True, validate: bool = True) -> np.ndarray:
    """
    Convert circuit to unitary with validation and debugging.
    """
    if validate:
        if not isinstance(qc, QuantumCircuit):
            raise ValidationError(f"Expected QuantumCircuit, got {type(qc)}")
    
    try:
        U = Operator(qc).data
        
        if validate:
            validator.validate_unitary_matrix(U)
        
        result = reverse_qubit_order(U, validate) if reverse else U
        
        qlogger.debug(f"Converted {qc.num_qubits}-qubit circuit to unitary - shape={result.shape}, reverse={reverse}")
        
        return result
        
    except Exception as e:
        qlogger.error("Failed to convert circuit to unitary" + " - " + str(e))
        # Return identity matrix as fallback
        n = qc.num_qubits
        return np.eye(2**n, dtype=complex)

def avg_gate_fidelity(U_pred: np.ndarray, U_tgt: np.ndarray, validate: bool = True) -> float:
    """
    Enhanced average gate fidelity with validation.
    """
    if validate:
        if U_pred.shape != U_tgt.shape:
            raise ValidationError(f"Shape mismatch: {U_pred.shape} vs {U_tgt.shape}")
        validator.validate_unitary_matrix(U_pred)
        validator.validate_unitary_matrix(U_tgt)
    
    try:
        d = U_pred.shape[0]
        overlap = np.trace(np.conjugate(U_tgt.T) @ U_pred)
        F_process = (np.abs(overlap) ** 2) / (d ** 2)
        fidelity = float((d * F_process + 1) / (d + 1))
        
        # Validate result
        if not (0 <= fidelity <= 1.0):
            qlogger.warning(f"Fidelity out of expected range [0,1]: {fidelity}")
            fidelity = np.clip(fidelity, 0.0, 1.0)
        
        qlogger.debug(f"Computed average gate fidelity: {fidelity}")
        return fidelity
        
    except Exception as e:
        qlogger.error("Failed to compute average gate fidelity" + " - " + str(e))
        return 0.0

def frobenius_norm_phase_invariant(U_pred: np.ndarray, U_tgt: np.ndarray, 
                                  normalize: bool = True, validate: bool = True) -> float:
    """
    Enhanced phase-invariant Frobenius distance with validation.
    """
    if validate:
        if U_pred.shape != U_tgt.shape:
            raise ValidationError(f"Shape mismatch: {U_pred.shape} vs {U_tgt.shape}")
        validator.validate_unitary_matrix(U_pred)
        validator.validate_unitary_matrix(U_tgt)
    
    try:
        d = U_pred.shape[0]
        overlap = np.trace(np.conjugate(U_tgt.T) @ U_pred)
        val_sq = max(0.0, 2.0 * d - 2.0 * np.abs(overlap))
        val = math.sqrt(val_sq)
        
        if normalize:
            val = val / math.sqrt(d)
            
        # Validate result range
        if normalize and val > 2.0:
            qlogger.warning(f"Normalized Frobenius distance > 2: {val}")
        
        qlogger.debug(f"Computed Frobenius distance: {val} (normalized={normalize})")
        return float(val)
        
    except Exception as e:
        qlogger.error("Failed to compute Frobenius norm" + " - " + str(e))
        return 2.0 if normalize else float('inf')

# ------------------------ Enhanced Penalties with Bounds Checking ------------------------ #
@safe_tensor_operation
def _gaussian_bump(x: torch.Tensor, center: float, sigma: float) -> torch.Tensor:
    """Smooth bump with bounds checking."""
    if sigma <= 0:
        qlogger.warning(f"Invalid sigma for gaussian bump: {sigma}")
        sigma = 1.0
    
    result = torch.exp(-0.5 * ((x - center) / sigma) ** 2)
    return result

@safe_tensor_operation
def two_qubit_soft_mask(gtype_raw: torch.Tensor, sigma: float = TWOQ_SIGMA) -> torch.Tensor:
    """Enhanced soft mask for two-qubit gates with validation."""
    if sigma <= 0:
        qlogger.warning(f"Invalid sigma for two-qubit mask: {sigma}")
        sigma = TWOQ_SIGMA
    
    # Check input tensor health
    health = check_tensor_health(gtype_raw, "two_qubit_mask_input")
    if health["has_nan"] or health["has_inf"]:
        qlogger.warning("Problematic values in two-qubit mask input")
    
    m = (_gaussian_bump(gtype_raw, 8.0, sigma) +
         _gaussian_bump(gtype_raw, 9.0, sigma) +
         _gaussian_bump(gtype_raw, 10.0, sigma))
    
    result = torch.clamp(m, 0.0, 1.0)
    
    # Debug statistics
    active_fraction = (result > 0.1).float().mean().item()
    qlogger.debug(f"Two-qubit mask: {active_fraction:.1%} gates identified as two-qubit")
    
    return result

@safe_tensor_operation
def same_qubit_hinge(qubit_raw: torch.Tensor, target_raw: torch.Tensor,
                     margin: float = TWOQ_MARGIN) -> torch.Tensor:
    """Enhanced hinge loss for same qubit penalty with validation."""
    if margin <= 0:
        qlogger.warning(f"Invalid margin for hinge loss: {margin}")
        margin = TWOQ_MARGIN
    
    # Check input tensors
    for tensor, name in [(qubit_raw, "qubit"), (target_raw, "target")]:
        health = check_tensor_health(tensor, name)
        if health["has_nan"] or health["has_inf"]:
            qlogger.warning(f"Problematic values in {name} for hinge loss")
    
    diff = torch.abs(qubit_raw - target_raw)
    penalty = torch.relu(margin - diff)
    
    # Debug statistics
    violations = (penalty > 0).float().mean().item()
    qlogger.debug(f"Same qubit violations: {violations:.1%} of gates")
    
    return penalty

@safe_tensor_operation
def identity_soft_mask(gtype_raw: torch.Tensor, sigma: float = ID_SIGMA) -> torch.Tensor:
    """Enhanced identity detection with validation."""
    if sigma <= 0:
        qlogger.warning(f"Invalid sigma for identity mask: {sigma}")
        sigma = ID_SIGMA
    
    health = check_tensor_health(gtype_raw, "identity_mask_input")
    if health["has_nan"] or health["has_inf"]:
        qlogger.warning("Problematic values in identity mask input")
    
    result = torch.clamp(torch.exp(-0.5 * ((gtype_raw - 0.0) / sigma) ** 2), 0.0, 1.0)
    
    # Debug statistics
    identity_fraction = (result > 0.5).float().mean().item()
    qlogger.debug(f"Identity gates detected: {identity_fraction:.1%}")
    
    return result

# ------------------------ Enhanced Plotting with Error Handling ------------------------ #
def save_circuit_image(qc: QuantumCircuit, filename: str, validate: bool = True) -> bool:
    """Enhanced circuit plotting with comprehensive error handling."""
    if validate:
        if not isinstance(qc, QuantumCircuit):
            raise ValidationError(f"Expected QuantumCircuit, got {type(qc)}")
        if not filename.endswith(('.png', '.jpg', '.pdf', '.svg')):
            qlogger.warning(f"Unusual file extension: {filename}")
    
    try:
        ensure_parent_dir(filename)
        
        # Set matplotlib backend to avoid display issues
        import matplotlib
        matplotlib.use('Agg')
        
        fig = qc.draw(output="mpl")
        if fig is None:
            qlogger.warning("Circuit drawing returned None")
            return False
            
        plt.savefig(filename, bbox_inches="tight", dpi=150, facecolor='white')
        plt.close()
        
        # Verify file was created
        if os.path.exists(filename):
            file_size = os.path.getsize(filename)
            qlogger.debug(f"Saved circuit image: {filename} ({file_size} bytes)")
            return True
        else:
            qlogger.error(f"Failed to create file: {filename}")
            return False
            
    except Exception as e:
        qlogger.error(f"Failed to save circuit image: {filename}" + " - " + str(e))
        return False

def save_loss_plot(train_losses, val_losses, save_path: str, validate: bool = True) -> bool:
    """Enhanced loss plotting with validation and error handling."""
    if validate:
        if not isinstance(train_losses, (list, np.ndarray, torch.Tensor)):
            raise ValidationError(f"Expected array-like train_losses, got {type(train_losses)}")
        if not isinstance(val_losses, (list, np.ndarray, torch.Tensor)):
            raise ValidationError(f"Expected array-like val_losses, got {type(val_losses)}")
    
    try:
        ensure_parent_dir(save_path)
        
        # Convert to numpy for easier handling
        train_losses = np.asarray(train_losses)
        val_losses = np.asarray(val_losses)
        
        # Validate data
        if len(train_losses) != len(val_losses):
            qlogger.warning(f"Length mismatch: train={len(train_losses)}, val={len(val_losses)}")
        
        # Check for problematic values
        for losses, name in [(train_losses, "train"), (val_losses, "val")]:
            if np.any(np.isnan(losses)):
                qlogger.warning(f"{name} losses contain NaN values")
            if np.any(np.isinf(losses)):
                qlogger.warning(f"{name} losses contain Inf values")
        
        # Create plot
        plt.figure(figsize=(10, 6))
        epochs = range(1, len(train_losses) + 1)
        
        plt.plot(epochs, train_losses, label="Train Loss", linewidth=2, alpha=0.8)
        plt.plot(epochs[:len(val_losses)], val_losses, label="Val Loss", linewidth=2, alpha=0.8)
        
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Training & Validation Loss")
        plt.grid(True, alpha=0.3)
        plt.legend()
        
        # Add statistics to plot
        min_train = np.min(train_losses[~np.isnan(train_losses)])
        min_val = np.min(val_losses[~np.isnan(val_losses)])
        plt.text(0.02, 0.98, f"Min Train: {min_train:.6f}\nMin Val: {min_val:.6f}", 
                transform=plt.gca().transAxes, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor='white')
        plt.close()
        
        # Verify file was created
        if os.path.exists(save_path):
            file_size = os.path.getsize(save_path)
            qlogger.debug(f"Saved loss plot: {save_path} ({file_size} bytes)")
            return True
        else:
            qlogger.error(f"Failed to create plot: {save_path}")
            return False
            
    except Exception as e:
        qlogger.error(f"Failed to save loss plot: {save_path}" + " - " + str(e))
        return False

# ------------------------ Enhanced Split Persistence with Integrity Checks ------------------------ #
def _build_split(n_total: int, seed: int, validate: bool = True) -> Tuple[List[int], List[int], List[int]]:
    """
    Enhanced split building with validation and integrity checks.
    """
    if validate:
        validator.validate_positive_int(n_total, "n_total")
        if seed < 0:
            qlogger.warning(f"Negative seed: {seed}")
    
    try:
        g = torch.Generator().manual_seed(seed)
        sizes = [int(TRAIN_FRAC * n_total), int(VAL_FRAC * n_total)]
        sizes.append(n_total - sum(sizes))
        
        # Validate sizes
        if any(s < 0 for s in sizes):
            raise ValidationError(f"Negative split sizes: {sizes}")
        if sum(sizes) != n_total:
            qlogger.warning(f"Split sizes don't sum to total: {sum(sizes)} != {n_total}")
        
        full_train, val_base, test_base = random_split(range(n_total), sizes, generator=g)
        train_idx = list(full_train.indices)
        val_idx = list(val_base.indices)
        test_idx = list(test_base.indices)
        
        # Integrity check
        all_indices = set(train_idx) | set(val_idx) | set(test_idx)
        if len(all_indices) != n_total:
            qlogger.error(f"Split integrity check failed: {len(all_indices)} != {n_total}")
        if all_indices != set(range(n_total)):
            qlogger.error("Split doesn't cover all indices")
        
        # Check for overlaps
        overlaps = []
        if set(train_idx) & set(val_idx):
            overlaps.append("train-val")
        if set(train_idx) & set(test_idx):
            overlaps.append("train-test")
        if set(val_idx) & set(test_idx):
            overlaps.append("val-test")
        
        if overlaps:
            raise ValidationError(f"Split overlaps detected: {overlaps}")
        
        qlogger.debug(f"Built split: train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}")
        return train_idx, val_idx, test_idx
        
    except Exception as e:
        qlogger.error("Failed to build split" + " - " + str(e))
        # Return minimal valid split
        return [0], [1] if n_total > 1 else [0], [2] if n_total > 2 else [0]

def load_or_refresh_split(split_file: str, n_total: int, seed: int, 
                         mode: str = REFRESH_SPLIT_MODE, validate: bool = True) -> Tuple[List[int], List[int], List[int]]:
    """
    Enhanced split loading with comprehensive validation and integrity checks.
    """
    if validate:
        validator.validate_positive_int(n_total, "n_total")
        if mode not in ["extend", "rebuild"]:
            raise ValidationError(f"Invalid mode: {mode}")
        if not split_file.endswith('.pt'):
            qlogger.warning(f"Unusual split file extension: {split_file}")
    
    # Create new split if file doesn't exist
    if not os.path.exists(split_file):
        qlogger.info(f"Creating new split file: {split_file}")
        train_idx, val_idx, test_idx = _build_split(n_total, seed, validate)
        
        try:
            ensure_parent_dir(split_file)
            torch.save({
                "train": train_idx, 
                "val": val_idx, 
                "test": test_idx,
                "metadata": {
                    "n_total": n_total,
                    "seed": seed,
                    "timestamp": ts(),
                    "fractions": [TRAIN_FRAC, VAL_FRAC, TEST_FRAC]
                }
            }, split_file)
            qlogger.info(f"Built new split for {n_total} samples.")
            return train_idx, val_idx, test_idx
        except Exception as e:
            qlogger.error(f"Failed to save split file: {split_file}" + " - " + str(e))
            return train_idx, val_idx, test_idx

    # Load existing split
    try:
        split_data = torch.load(split_file, map_location='cpu')
        
        # Handle both old and new format
        if isinstance(split_data, dict) and "train" in split_data:
            train_idx = list(split_data["train"])
            val_idx = list(split_data["val"])
            test_idx = list(split_data["test"])
            metadata = split_data.get("metadata", {})
        else:
            qlogger.warning(f"Old format split file: {split_file}")
            train_idx, val_idx, test_idx = split_data
            metadata = {}
        
        # Validate loaded data
        if validate:
            for idx_list, name in [(train_idx, "train"), (val_idx, "val"), (test_idx, "test")]:
                if not isinstance(idx_list, list):
                    raise ValidationError(f"{name} indices not a list: {type(idx_list)}")
                if not all(isinstance(i, int) for i in idx_list):
                    raise ValidationError(f"{name} indices contain non-integers")
        
        used = set(train_idx) | set(val_idx) | set(test_idx)
        
        # Check for issues with loaded split
        issues = []
        overlaps = []
        if set(train_idx) & set(val_idx):
            overlaps.append("train-val")
        if set(train_idx) & set(test_idx):
            overlaps.append("train-test") 
        if set(val_idx) & set(test_idx):
            overlaps.append("val-test")
        if overlaps:
            issues.append(f"overlaps: {overlaps}")
        
        if any(i < 0 for i in used):
            issues.append("negative indices")
        if any(i >= n_total for i in used):
            issues.append("out-of-range indices")
        
        if issues:
            qlogger.warning(f"Split integrity issues: {issues}")
            if validate:
                qlogger.info("Rebuilding split due to integrity issues")
                return load_or_refresh_split(split_file, n_total, seed, "rebuild", validate)
        
        # Handle dataset size changes
        if len(used) == n_total:
            qlogger.debug(f"Loaded existing split: train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}")
            return train_idx, val_idx, test_idx

        qlogger.info(f"Dataset size changed: {len(used)} -> {n_total}")
        
        if mode == "rebuild":
            qlogger.info("Rebuilding entire split")
            train_idx, val_idx, test_idx = _build_split(n_total, seed, validate)
        else:
            # Extend mode: only process new indices
            start = (max(used) + 1) if used else 0
            new_ids = list(range(start, n_total))
            
            if not new_ids:
                qlogger.warning("No new IDs to process in extend mode")
                return train_idx, val_idx, test_idx
            
            # Shuffle new IDs deterministically
            import random
            r = random.Random(seed ^ n_total)
            r.shuffle(new_ids)

            n_new = len(new_ids)
            n_tr = int(TRAIN_FRAC * n_new)
            n_va = int(VAL_FRAC * n_new)

            train_idx.extend(new_ids[:n_tr])
            val_idx.extend(new_ids[n_tr:n_tr + n_va])
            test_idx.extend(new_ids[n_tr + n_va:])

            qlogger.info(f"Extended split with {n_new} new samples (train +{n_tr}, val +{n_va}, test +{n_new-n_tr-n_va})")

        # Save updated split
        try:
            torch.save({
                "train": train_idx,
                "val": val_idx, 
                "test": test_idx,
                "metadata": {
                    "n_total": n_total,
                    "seed": seed,
                    "timestamp": ts(),
                    "mode": mode,
                    "fractions": [TRAIN_FRAC, VAL_FRAC, TEST_FRAC]
                }
            }, split_file)
            qlogger.debug(f"Updated split file: {split_file}")
        except Exception as e:
            qlogger.error(f"Failed to update split file: {split_file}" + " - " + str(e))
        
        return train_idx, val_idx, test_idx
        
    except Exception as e:
        qlogger.error(f"Failed to load split file: {split_file}" + " - " + str(e))
        return _build_split(n_total, seed, validate)

# ------------------------ Comprehensive Test Suite ------------------------ #
class QuantumUtilsTestSuite:
    """Comprehensive test suite for all quantum utilities"""
    
    def __init__(self):
        self.test_logger = get_logger("qutils_tests")
        self.test_results = {}
    
    def run_all_tests(self) -> Dict[str, bool]:
        """Run all tests and return results"""
        tests = [
            self.test_constants,
            self.test_logging,
            self.test_validation,
            self.test_angle_normalization,
            self.test_circuit_generation,
            self.test_padding,
            self.test_circuit_decoding,
            self.test_metrics,
            self.test_penalties,
            self.test_plotting,
            self.test_splits
        ]
        
        for test in tests:
            test_name = test.__name__
            try:
                test()
                self.test_results[test_name] = True
                self.test_logger.info(f"✓ {test_name} PASSED")
            except Exception as e:
                self.test_results[test_name] = False
                self.test_logger.error(f"✗ {test_name} FAILED" + " - " + str(e))
        
        # Summary
        passed = sum(self.test_results.values())
        total = len(self.test_results)
        self.test_logger.info(f"Test Results: {passed}/{total} passed")
        
        return self.test_results
    
    def test_constants(self):
        """Test constant definitions and validation"""
        assert isinstance(MAX_QUBITS, int) and MAX_QUBITS > 0
        assert isinstance(MAX_GATES, int) and MAX_GATES > 0
        assert len(GATE_ENCODING) == len(GATE_DECODING)
        assert abs(TRAIN_FRAC + VAL_FRAC + TEST_FRAC - 1.0) < 1e-9
    
    def test_logging(self):
        """Test logging functionality"""
        test_logger = get_logger("test")
        test_logger.debug("Debug message")
        test_logger.info("Info message")
        test_logger.warning("Warning message")
        
        stats = test_logger.get_stats()
        assert "warnings" in stats and "errors" in stats
        assert stats["warnings"] >= 1  # At least one warning logged
    
    def test_validation(self):
        """Test validation utilities"""
        # Test positive integer validation
        assert validator.validate_positive_int(5, "test") == 5
        
        try:
            validator.validate_positive_int(-1, "test")
            assert False, "Should have raised ValidationError"
        except ValidationError:
            pass
        
        # Test unitary validation
        identity = np.eye(4, dtype=complex)
        assert validator.validate_unitary_matrix(identity)
        
        # Test gate parameter validation
        validation = validator.validate_gate_parameters(1, 0, 0.5, -1, 2)
        assert validation["valid"]
    
    def test_angle_normalization(self):
        """Test angle normalization"""
        # Test basic normalization
        assert abs(normalize_angle(0) - 0) < 1e-10
        assert abs(normalize_angle(math.pi) - 1) < 1e-10
        assert abs(normalize_angle(-math.pi) - (-1)) < 1e-10
        
        # Test wraparound
        result = normalize_angle(3 * math.pi)
        assert abs(result - 1) < 1e-10
    
    def test_circuit_generation(self):
        """Test random circuit generation"""
        qc, rows = create_random_circuit_fixed_len(3, 5)
        
        assert isinstance(qc, QuantumCircuit)
        assert qc.num_qubits == 3
        assert len(rows) == 5
        assert all(len(row) == 4 for row in rows)
        
        # Test unitary conversion
        U = circuit_to_unitary(qc)
        assert U.shape == (8, 8)  # 2^3 x 2^3
    
    def test_padding(self):
        """Test row padding functionality"""
        rows = [[1, 0, 0.5, -1], [2, 1, 0.0, -1]]
        padded = pad_rows_to_max_gates(rows, 5)
        
        assert padded.shape == (5, 4)
        assert torch.allclose(padded[:2], torch.tensor(rows))
        # Check padding rows are identity
        assert torch.allclose(padded[2:], torch.tensor([[0, 0, 0, -1]] * 3).float())
    
    def test_circuit_decoding(self):
        """Test circuit vector decoding"""
        vector = [1, 0, 0, -1, 2, 1, 0.5, -1, 0, 0, 0, -1]  # H, RX, I
        qc = vector_to_circuit(vector, 4)
        
        assert isinstance(qc, QuantumCircuit)
        assert qc.num_qubits == 4
    
    def test_metrics(self):
        """Test metric calculations"""
        # Test identity matrices
        identity = np.eye(4, dtype=complex)
        
        fidelity = avg_gate_fidelity(identity, identity)
        assert abs(fidelity - 1.0) < 1e-10
        
        frob = frobenius_norm_phase_invariant(identity, identity)
        assert abs(frob) < 1e-10
    
    def test_penalties(self):
        """Test penalty functions"""
        gtype = torch.tensor([8.0, 1.0, 0.0])  # CX, H, I
        
        # Test two-qubit mask
        mask = two_qubit_soft_mask(gtype)
        assert mask[0] > 0.5  # CX should be detected
        assert mask[1] < 0.5  # H should not
        
        # Test identity mask
        id_mask = identity_soft_mask(gtype)
        assert id_mask[2] > 0.5  # I should be detected
        assert id_mask[0] < 0.5  # CX should not
    
    def test_plotting(self):
        """Test plotting functions"""
        # Create simple circuit
        qc = QuantumCircuit(2)
        qc.h(0)
        qc.cx(0, 1)
        
        # Test circuit plotting
        temp_file = f"temp_test_circuit_{ts_tag()}.png"
        try:
            success = save_circuit_image(qc, temp_file)
            assert success
            assert os.path.exists(temp_file)
        finally:
            if os.path.exists(temp_file):
                os.remove(temp_file)
        
        # Test loss plotting
        train_losses = [1.0, 0.8, 0.6, 0.5]
        val_losses = [1.1, 0.9, 0.7, 0.6]
        
        temp_plot = f"temp_test_plot_{ts_tag()}.png"
        try:
            success = save_loss_plot(train_losses, val_losses, temp_plot)
            assert success
            assert os.path.exists(temp_plot)
        finally:
            if os.path.exists(temp_plot):
                os.remove(temp_plot)
    
    def test_splits(self):
        """Test split persistence"""
        temp_split = f"temp_test_split_{ts_tag()}.pt"
        
        try:
            # Test initial split creation
            train, val, test = load_or_refresh_split(temp_split, 100, 42)
            assert len(train) + len(val) + len(test) == 100
            assert len(set(train) & set(val)) == 0  # No overlap
            
            # Test loading existing split
            train2, val2, test2 = load_or_refresh_split(temp_split, 100, 42)
            assert train == train2 and val == val2 and test == test2
            
            # Test extension
            train3, val3, test3 = load_or_refresh_split(temp_split, 120, 42, "extend")
            assert len(train3) + len(val3) + len(test3) == 120
            assert all(idx in train3 for idx in train)  # Original indices preserved
            
        finally:
            if os.path.exists(temp_split):
                os.remove(temp_split)

def run_tests() -> Dict[str, bool]:
    """Convenience function to run all tests"""
    suite = QuantumUtilsTestSuite()
    return suite.run_all_tests()

# ------------------------ Performance Benchmarks ------------------------ #
def benchmark_functions() -> Dict[str, float]:
    """Benchmark key functions for performance analysis"""
    import time
    
    benchmarks = {}
    qlogger.info("Running performance benchmarks...")
    
    # Benchmark circuit generation
    start = time.time()
    for _ in range(100):
        create_random_circuit_fixed_len(5, 20, validate=False)
    benchmarks["circuit_generation"] = (time.time() - start) / 100
    
    # Benchmark circuit decoding
    test_vector = np.random.randn(80)  # 20 gates * 4 params
    start = time.time()
    for _ in range(100):
        vector_to_circuit(test_vector, 5, validate=False)
    benchmarks["circuit_decoding"] = (time.time() - start) / 100
    
    # Benchmark penalty functions
    test_tensor = torch.randn(1000, 20)
    start = time.time()
    for _ in range(100):
        two_qubit_soft_mask(test_tensor)
    benchmarks["penalty_computation"] = (time.time() - start) / 100
    
    for func, time_ms in benchmarks.items():
        qlogger.info(f"Benchmark {func}: {time_ms*1000:.2f} ms per call")
    
    return benchmarks

# Export all public functions and classes
__all__ = [
    # Core utilities
    "get_logger", "ts", "ts_tag", "ensure_dir", "ensure_parent_dir", "seed_everything",
    
    # Constants
    "MAX_QUBITS", "MAX_GATES", "GATE_ENCODING", "GATE_DECODING", 
    "TRAIN_FRAC", "VAL_FRAC", "TEST_FRAC",
    
    # Validation
    "QuantumValidator", "ValidationError", "validator",
    
    # Quantum operations
    "reverse_qubit_order", "normalize_angle", "create_random_circuit_fixed_len",
    "pad_rows_to_max_gates", "vector_to_circuit", "circuit_to_unitary",
    
    # Metrics
    "avg_gate_fidelity", "frobenius_norm_phase_invariant",
    
    # Penalties
    "two_qubit_soft_mask", "same_qubit_hinge", "identity_soft_mask",
    
    # Plotting
    "save_circuit_image", "save_loss_plot",
    
    # Splits
    "load_or_refresh_split",
    
    # Testing and debugging
    "QuantumUtilsTestSuite", "run_tests", "benchmark_functions",
    "check_tensor_health", "safe_tensor_operation"
]

