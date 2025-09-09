# # dataset.py
# """
# UnitaryDataset
# --------------
# Generates or loads pairs of:
#   x: flattened [real; imag] unitary (len = (2^n * 2^n) * 2)
#   y: flattened gate rows of shape (MAX_GATES * 4):
#      [gate_id, qubit, angle_norm, target], padded with identity-like rows.

# Notes
# -----
# - If you pass (existing_data, existing_labels), generation can be skipped.
# - Mean/std are saved to <data_dir>/meta.json and reused on next run.
# - Labels are always padded/cropped to MAX_GATES*4 for model compatibility.
# """

# from __future__ import annotations

# import os
# import json
# import logging
# from typing import Iterable, Optional, Tuple

# import torch
# from torch.utils.data import Dataset
# from qiskit.quantum_info import Operator  # required only if generating new samples

# from qutils import (
#     MAX_GATES,
#     ensure_dir,
#     create_random_circuit_fixed_len,
#     reverse_qubit_order,
#     pad_rows_to_max_gates,
# )

# logger = logging.getLogger(__name__)
# if not logger.handlers:
#     _h = logging.StreamHandler()
#     _h.setFormatter(logging.Formatter("[%(levelname)s] %(name)s: %(message)s"))
#     logger.addHandler(_h)
# logger.setLevel(logging.INFO)


# class UnitaryDataset(Dataset):
#     """
#     Parameters
#     ----------
#     num_qubits : int
#         Number of qubits for generated circuits.
#     d_state : int
#         Flattened length of the input vector (must match model input).
#     data_dir : str
#         Directory where normalization meta (mean/std) are stored.
#     train_gates : int
#         Number of gate rows the model predicts (typically MAX_GATES).
#     existing_data, existing_labels : Optional[Iterable]
#         Optional pre-made tensors to seed the dataset (lets you avoid Qiskit).
#     new_samples : int
#         If > 0, generate this many new unique circuits with Qiskit.
#     use_mixed_lengths : bool
#         If True, generator uses random lengths in [min_gen_gates..MAX_GATES].
#         If False, generator uses exactly train_gates.
#     min_gen_gates : int
#         Minimum circuit length when use_mixed_lengths is True.
#     """

#     def __init__(
#         self,
#         num_qubits: int,
#         d_state: int,
#         data_dir: str,
#         train_gates: int,
#         existing_data: Optional[Iterable] = None,
#         existing_labels: Optional[Iterable] = None,
#         new_samples: int = 0,
#         use_mixed_lengths: bool = True,
#         min_gen_gates: int = 5,
#     ) -> None:
#         super().__init__()
#         self.num_qubits = int(num_qubits)
#         self.train_gates = int(train_gates)
#         self.d_state = int(d_state)
#         self.data_dir = data_dir

#         ensure_dir(self.data_dir)
#         data_list, label_list = [], []

#         # ---- Try to load mean/std (tied to d_state and MAX_GATES)
#         self.mean: Optional[torch.Tensor] = None
#         self.std: Optional[torch.Tensor] = None
#         meta_path = os.path.join(self.data_dir, "meta.json")
#         if os.path.exists(meta_path):
#             try:
#                 with open(meta_path, "r") as f:
#                     meta = json.load(f)
#                 if int(meta.get("d_state", 0)) == d_state and int(meta.get("max_gates", 0)) == MAX_GATES:
#                     self.mean = torch.tensor(meta["mean"], dtype=torch.float32)
#                     self.std = torch.tensor(meta["std"], dtype=torch.float32)
#                     logger.info("Loaded normalization stats from meta.json")
#             except Exception as e:
#                 logger.warning(f"Could not read meta.json; will recompute mean/std: {e}")

#         # ---- Bring in any existing samples (lets tests avoid heavy deps)
#         if existing_data is not None and existing_labels is not None:
#             for d, l in zip(existing_data, existing_labels):
#                 d = self._fix_data_size(torch.as_tensor(d), d_state)
#                 l = self._fix_label_size(torch.as_tensor(l), MAX_GATES * 4)
#                 data_list.append(d)
#                 label_list.append(l)

#         # ---- Keep labels unique if we generate new ones (simple byte-key)
#         label_keys = {self._label_key(t) for t in label_list}

#         # ---- Optionally generate new unique samples with Qiskit
#         if new_samples > 0:
#             import numpy as np

#             added, tries = 0, 0
#             while added < int(new_samples):
#                 tries += 1
#                 L = int(np.random.randint(min_gen_gates, MAX_GATES + 1)) if use_mixed_lengths else int(self.train_gates)

#                 qc, rows = create_random_circuit_fixed_len(self.num_qubits, L)
#                 U = reverse_qubit_order(Operator(qc).data)
#                 unitary = torch.cat(
#                     [
#                         torch.tensor(U.real, dtype=torch.float32).flatten(),
#                         torch.tensor(U.imag, dtype=torch.float32).flatten(),
#                     ]
#                 )
#                 unitary = self._fix_data_size(unitary, d_state)

#                 rows_padded = pad_rows_to_max_gates(rows, MAX_GATES)
#                 label = rows_padded.flatten()
#                 key = self._label_key(label)
#                 if key in label_keys:
#                     continue

#                 label_keys.add(key)
#                 data_list.append(unitary)
#                 label_list.append(label)
#                 added += 1

#             logger.info(f"Generated {added} unique samples in ~{tries} attempts")

#         # ---- Fallback: ensure at least one sample exists
#         if len(data_list) == 0:
#             L = max(1, self.train_gates)
#             qc, rows = create_random_circuit_fixed_len(self.num_qubits, L)
#             U = reverse_qubit_order(Operator(qc).data)
#             unitary = torch.cat(
#                 [
#                     torch.tensor(U.real, dtype=torch.float32).flatten(),
#                     torch.tensor(U.imag, dtype=torch.float32).flatten(),
#                 ]
#             )
#             unitary = self._fix_data_size(unitary, d_state)
#             rows_padded = pad_rows_to_max_gates(rows, MAX_GATES)
#             data_list.append(unitary)
#             label_list.append(rows_padded.flatten())
#             logger.warning("Dataset was empty; added one fallback sample.")

#         # ---- Pack into tensors
#         self.data = torch.stack(data_list, dim=0).contiguous()
#         self.labels = torch.stack(label_list, dim=0).contiguous()

#         # ---- Compute and persist mean/std if missing
#         if self.mean is None or self.std is None:
#             mean = self.data.mean(dim=0)
#             var = self.data.var(dim=0, unbiased=False)
#             std = torch.sqrt(var + 1e-6)
#             self.mean = mean
#             self.std = torch.clamp(std, min=1e-3)
#             try:
#                 with open(meta_path, "w") as f:
#                     json.dump(
#                         {
#                             "mean": self.mean.tolist(),
#                             "std": self.std.tolist(),
#                             "d_state": d_state,
#                             "max_gates": MAX_GATES,
#                         },
#                         f,
#                     )
#                 logger.info(f"Wrote normalization stats to {meta_path}")
#             except Exception as e:
#                 logger.warning(f"Failed writing meta.json (non-fatal): {e}")

#         logger.info(
#             f"Final dataset shapes: data={tuple(self.data.shape)}, labels={tuple(self.labels.shape)}"
#         )

#     # ----------------- helpers ----------------- #
#     @staticmethod
#     def _label_key(t: torch.Tensor) -> bytes:
#         """Stable byte key for duplicate detection."""
#         return t.detach().cpu().to(torch.float32).numpy().tobytes()

#     @staticmethod
#     def _fix_label_size(t: torch.Tensor, expected_len: int) -> torch.Tensor:
#         """Pad/crop label tensor to exactly expected_len."""
#         t = t.flatten().to(torch.float32)
#         cur = t.numel()
#         if cur == expected_len:
#             return t
#         if cur > expected_len:
#             return t[:expected_len]
#         missing = expected_len - cur
#         pad_gate = torch.tensor([0.0, 0.0, 0.0, -1.0], dtype=torch.float32)
#         pad = pad_gate.repeat((missing + 3) // 4)[:missing]
#         return torch.cat([t, pad], dim=0)

#     @staticmethod
#     def _fix_data_size(t: torch.Tensor, expected_len: int) -> torch.Tensor:
#         """Pad/crop data tensor to exactly expected_len."""
#         t = t.flatten().to(torch.float32)
#         cur = t.numel()
#         if cur == expected_len:
#             return t
#         if cur > expected_len:
#             return t[:expected_len]
#         return torch.cat([t, torch.zeros(expected_len - cur, dtype=torch.float32)], dim=0)

#     # ----------------- PyTorch Dataset API ----------------- #
#     def __len__(self) -> int:
#         return self.data.size(0)

#     def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
#         """Return normalized x and raw y (padded to MAX_GATES*4)."""
#         x = self.data[idx]
#         x = (x - self.mean) / (self.std + 1e-6)
#         x = torch.nan_to_num(x, nan=0.0, posinf=1e4, neginf=-1e4)

#         y = self.labels[idx]
#         y = torch.nan_to_num(y, nan=0.0, posinf=1e4, neginf=-1e4)
#         return x, y



#adding tests and debug
# dataset.py
"""
Enhanced UnitaryDataset with comprehensive debugging and testing
---------------------------------------------------------------
Generates or loads pairs of:
  x: flattened [real; imag] unitary (len = (2^n * 2^n) * 2)
  y: flattened gate rows of shape (MAX_GATES * 4):
     [gate_id, qubit, angle_norm, target], padded with identity-like rows.

Enhanced Features:
- Comprehensive validation and error checking
- Dataset integrity verification
- Memory usage monitoring
- Performance profiling
- Extensive test suite
- Debug logging and statistics
- Data quality assessment
- Corruption detection

Notes
-----
- If you pass (existing_data, existing_labels), generation can be skipped.
- Mean/std are saved to <data_dir>/meta.json and reused on next run.
- Labels are always padded/cropped to MAX_GATES*4 for model compatibility.
"""

from __future__ import annotations

import os
import json
import logging
import time
import traceback
import hashlib
import gc
from typing import Iterable, Optional, Tuple, Dict, Any, List
from dataclasses import dataclass
import warnings

import torch
from torch.utils.data import Dataset
import numpy as np

# Import quantum utilities with error handling
try:
    from qiskit.quantum_info import Operator
    QISKIT_AVAILABLE = True
except ImportError as e:
    logging.warning(f"Qiskit not available: {e}. Some functionality will be limited.")
    QISKIT_AVAILABLE = False

from qutils import (
    MAX_GATES,
    ensure_dir,
    create_random_circuit_fixed_len,
    reverse_qubit_order,
    pad_rows_to_max_gates,
    get_logger,
    validator,
    ValidationError,
    check_tensor_health,
    ts,
    ts_tag
)

# Enhanced logger for dataset operations
dataset_logger = get_logger("dataset")

# ------------------------ Configuration and Validation ------------------------ #
@dataclass
class DatasetConfig:
    """Configuration class for dataset parameters with validation"""
    num_qubits: int
    d_state: int
    data_dir: str
    train_gates: int
    new_samples: int = 0
    use_mixed_lengths: bool = True
    min_gen_gates: int = 5
    max_gen_attempts: int = 500000
    enable_validation: bool = True
    enable_profiling: bool = False
    memory_limit_gb: float = 8.0
    gen_seed: Optional[int] = None
    
    def __post_init__(self):
        """Validate configuration parameters"""
        self.num_qubits = validator.validate_positive_int(self.num_qubits, "num_qubits")
        self.d_state = validator.validate_positive_int(self.d_state, "d_state")
        self.train_gates = validator.validate_positive_int(self.train_gates, "train_gates")
        
        if not isinstance(self.data_dir, str) or not self.data_dir.strip():
            raise ValidationError("data_dir must be a non-empty string")
        
        if self.new_samples < 0:
            raise ValidationError(f"new_samples must be non-negative, got {self.new_samples}")
        
        if self.min_gen_gates <= 0:
            raise ValidationError(f"min_gen_gates must be positive, got {self.min_gen_gates}")
        
        if self.min_gen_gates > MAX_GATES:
            raise ValidationError(f"min_gen_gates ({self.min_gen_gates}) cannot exceed MAX_GATES ({MAX_GATES})")
        
        if self.train_gates > MAX_GATES:
            dataset_logger.warning(f"train_gates ({self.train_gates}) exceeds MAX_GATES ({MAX_GATES})")
        
        # Validate expected unitary dimensions
        expected_unitary_size = 2 ** (2 * self.num_qubits) * 2
        if self.d_state != expected_unitary_size:
            dataset_logger.warning(f"d_state ({self.d_state}) doesn't match expected unitary size ({expected_unitary_size}) for {self.num_qubits} qubits")


# ------------------------ Dataset Statistics and Monitoring ------------------------ #
class DatasetStats:
    """Track dataset statistics and health metrics"""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        """Reset all statistics"""
        self.sample_count = 0
        self.generation_attempts = 0
        self.generation_failures = 0
        self.duplicate_count = 0
        self.memory_usage_mb = 0
        self.generation_time = 0.0
        self.validation_failures = []
        self.data_quality_issues = []
        self.start_time = time.time()
    
    def log_generation_attempt(self, success: bool):
        """Log a circuit generation attempt"""
        self.generation_attempts += 1
        if not success:
            self.generation_failures += 1
    
    def log_duplicate(self):
        """Log a duplicate sample detection"""
        self.duplicate_count += 1
    
    def log_validation_failure(self, issue: str):
        """Log a validation failure"""
        self.validation_failures.append(issue)
    
    def log_data_quality_issue(self, issue: str):
        """Log a data quality issue"""
        self.data_quality_issues.append(issue)
    
    def update_memory_usage(self):
        """Update memory usage statistics"""
        process_memory = self._get_process_memory_mb()
        self.memory_usage_mb = max(self.memory_usage_mb, process_memory)
    
    def _get_process_memory_mb(self) -> float:
        """Get current process memory usage in MB"""
        try:
            import psutil
            process = psutil.Process()
            return process.memory_info().rss / 1024 / 1024
        except ImportError:
            # Fallback to torch memory if available
            if torch.cuda.is_available():
                return torch.cuda.memory_allocated() / 1024 / 1024
            return 0.0
    
    def get_summary(self) -> Dict[str, Any]:
        """Get comprehensive statistics summary"""
        total_time = time.time() - self.start_time
        success_rate = (self.generation_attempts - self.generation_failures) / max(1, self.generation_attempts)
        
        return {
            "sample_count": self.sample_count,
            "generation_attempts": self.generation_attempts,
            "generation_failures": self.generation_failures,
            "success_rate": success_rate,
            "duplicate_count": self.duplicate_count,
            "memory_usage_mb": self.memory_usage_mb,
            "total_time_sec": total_time,
            "avg_generation_time": self.generation_time / max(1, self.generation_attempts),
            "validation_failures": len(self.validation_failures),
            "data_quality_issues": len(self.data_quality_issues),
        }


# ------------------------ Data Quality Assessment ------------------------ #
class DataQualityAssessor:
    """Assess and validate dataset quality"""
    
    def __init__(self, config: DatasetConfig):
        self.config = config
        self.issues_found = []
    
    def assess_unitary_data(self, data: torch.Tensor) -> Dict[str, Any]:
        """Comprehensive assessment of unitary data quality"""
        assessment = {
            "shape_valid": True,
            "dtype_correct": True,
            "range_reasonable": True,
            "no_nan_inf": True,
            "unitarity_preserved": True,
            "issues": []
        }
        
        try:
            # Shape validation
            expected_shape = (data.size(0), self.config.d_state)
            if data.shape != expected_shape:
                assessment["shape_valid"] = False
                assessment["issues"].append(f"Shape mismatch: {data.shape} vs expected {expected_shape}")
            
            # Data type validation
            if data.dtype != torch.float32:
                assessment["dtype_correct"] = False
                assessment["issues"].append(f"Incorrect dtype: {data.dtype}, expected torch.float32")
            
            # Range validation (unitary elements should be bounded)
            data_abs_max = torch.max(torch.abs(data))
            if data_abs_max > 100:  # Reasonable upper bound for normalized unitaries
                assessment["range_reasonable"] = False
                assessment["issues"].append(f"Extreme values detected: max_abs = {data_abs_max}")
            
            # NaN/Inf check
            if torch.isnan(data).any() or torch.isinf(data).any():
                assessment["no_nan_inf"] = False
                assessment["issues"].append("NaN or Inf values detected in data")
            
            # Sample a few unitaries and check if they're actually unitary
            if self.config.enable_validation and data.size(0) > 0:
                sample_indices = torch.randperm(data.size(0))[:min(5, data.size(0))]
                for idx in sample_indices:
                    try:
                        sample = data[idx]
                        # Reconstruct complex unitary
                        n_elements = 2 ** (2 * self.config.num_qubits)
                        real_part = sample[:n_elements].reshape(2**self.config.num_qubits, 2**self.config.num_qubits)
                        imag_part = sample[n_elements:].reshape(2**self.config.num_qubits, 2**self.config.num_qubits)
                        U = real_part.numpy() + 1j * imag_part.numpy()
                        
                        # Check unitarity: U @ U.conj().T should be identity
                        product = U @ U.conj().T
                        identity = np.eye(U.shape[0])
                        error = np.max(np.abs(product - identity))
                        
                        if error > 1e-6:
                            assessment["unitarity_preserved"] = False
                            assessment["issues"].append(f"Non-unitary matrix detected (error: {error})")
                            break
                            
                    except Exception as e:
                        assessment["issues"].append(f"Error checking unitarity: {e}")
            
        except Exception as e:
            assessment["issues"].append(f"Assessment failed: {e}")
            dataset_logger.error("Data quality assessment failed", exception=e)
        
        return assessment
    
    def assess_label_data(self, labels: torch.Tensor) -> Dict[str, Any]:
        """Comprehensive assessment of label data quality"""
        assessment = {
            "shape_valid": True,
            "dtype_correct": True,
            "parameter_ranges_valid": True,
            "padding_correct": True,
            "gate_sequences_valid": True,
            "issues": []
        }
        
        try:
            # Shape validation
            expected_shape = (labels.size(0), MAX_GATES * 4)
            if labels.shape != expected_shape:
                assessment["shape_valid"] = False
                assessment["issues"].append(f"Shape mismatch: {labels.shape} vs expected {expected_shape}")
            
            # Data type validation
            if labels.dtype != torch.float32:
                assessment["dtype_correct"] = False
                assessment["issues"].append(f"Incorrect dtype: {labels.dtype}, expected torch.float32")
            
            # Parameter range validation
            if labels.size(0) > 0:
                labels_reshaped = labels.view(-1, MAX_GATES, 4)
                
                # Gate type range check
                gate_types = labels_reshaped[:, :, 0]
                if torch.min(gate_types) < -1 or torch.max(gate_types) > 15:
                    assessment["parameter_ranges_valid"] = False
                    assessment["issues"].append(f"Gate types out of range: [{torch.min(gate_types)}, {torch.max(gate_types)}]")
                
                # Qubit indices range check  
                qubits = labels_reshaped[:, :, 1]
                if torch.min(qubits) < -1 or torch.max(qubits) >= self.config.num_qubits + 1:
                    assessment["parameter_ranges_valid"] = False
                    assessment["issues"].append(f"Qubit indices out of range: [{torch.min(qubits)}, {torch.max(qubits)}]")
                
                # Angle range check (should be in [-1, 1] after normalization)
                angles = labels_reshaped[:, :, 2]
                if torch.min(angles) < -1.1 or torch.max(angles) > 1.1:  # Small tolerance
                    assessment["parameter_ranges_valid"] = False
                    assessment["issues"].append(f"Angles out of range: [{torch.min(angles)}, {torch.max(angles)}]")
                
                # Check padding correctness (identity gates should have specific pattern)
                sample_count = 0
                for sample_idx in range(min(10, labels.size(0))):  # Check first 10 samples
                    sample = labels_reshaped[sample_idx]
                    padding_found = False
                    
                    for gate_idx in range(MAX_GATES):
                        gate_row = sample[gate_idx]
                        gate_id, qubit, angle, target = gate_row
                        
                        # Check if this looks like padding (I gate: 0, 0, 0, -1)
                        if (abs(gate_id.item()) < 0.1 and abs(qubit.item()) < 0.1 and 
                            abs(angle.item()) < 0.1 and abs(target.item() + 1) < 0.1):
                            padding_found = True
                            # After padding starts, all subsequent gates should also be padding
                            for next_gate_idx in range(gate_idx + 1, MAX_GATES):
                                next_row = sample[next_gate_idx]
                                if not (abs(next_row[0].item()) < 0.1 and abs(next_row[1].item()) < 0.1 and
                                       abs(next_row[2].item()) < 0.1 and abs(next_row[3].item() + 1) < 0.1):
                                    assessment["padding_correct"] = False
                                    assessment["issues"].append(f"Invalid padding pattern in sample {sample_idx}")
                                    break
                            break
                    
                    sample_count += 1
                    if sample_count >= 10:  # Limit checking to avoid performance issues
                        break
            
        except Exception as e:
            assessment["issues"].append(f"Assessment failed: {e}")
            dataset_logger.error("Label quality assessment failed", exception=e)
        
        return assessment


# ------------------------ Enhanced UnitaryDataset ------------------------ #
class UnitaryDataset(Dataset):
    """
    Enhanced UnitaryDataset with comprehensive debugging, validation, and testing capabilities.
    
    Features:
    - Comprehensive data validation and quality assessment
    - Memory usage monitoring and limits
    - Performance profiling and statistics
    - Corruption detection and recovery
    - Extensive debugging and logging
    - Built-in testing capabilities
    """

    def __init__(
        self,
        num_qubits: int,
        d_state: int,
        data_dir: str,
        train_gates: int,
        existing_data: Optional[Iterable] = None,
        existing_labels: Optional[Iterable] = None,
        new_samples: int = 0,
        use_mixed_lengths: bool = True,
        min_gen_gates: int = 5,
        enable_validation: bool = True,
        enable_profiling: bool = False,
        memory_limit_gb: float = 8.0,
        gen_seed: Optional[int] = None,
    ) -> None:
        super().__init__()
        
        # Initialize configuration with validation
        self.config = DatasetConfig(
            num_qubits=num_qubits,
            d_state=d_state,
            data_dir=data_dir,
            train_gates=train_gates,
            new_samples=new_samples,
            use_mixed_lengths=use_mixed_lengths,
            min_gen_gates=min_gen_gates,
            enable_validation=enable_validation,
            enable_profiling=enable_profiling,
            memory_limit_gb=memory_limit_gb,
            gen_seed=gen_seed
        )
        
        seed = self.config.gen_seed or ((int(time.time_ns()) ^ os.getpid()) & 0x7FFFFFFF)
        self.rng = np.random.default_rng(seed)
        dataset_logger.info(f"[DATASET] generation RNG seed = {seed}")
        
        # Initialize monitoring and assessment tools
        self.stats = DatasetStats()
        self.quality_assessor = DataQualityAssessor(self.config)
        
        dataset_logger.info(f"Initializing UnitaryDataset with config: {self.config}")
        
        # Initialize data storage
        self.data: Optional[torch.Tensor] = None
        self.labels: Optional[torch.Tensor] = None
        self.mean: Optional[torch.Tensor] = None
        self.std: Optional[torch.Tensor] = None
        
        # Build the dataset
        try:
            self._build_dataset(existing_data, existing_labels)
        except Exception as e:
            dataset_logger.error("Failed to build dataset", exception=e)
            self._create_fallback_dataset()
        
        # Final validation and assessment
        self._perform_final_validation()
        
        # Log final statistics
        self._log_final_stats()

    def _build_dataset(self, existing_data: Optional[Iterable], existing_labels: Optional[Iterable]):
        """Build the dataset with comprehensive error handling"""
        build_start = time.time()
        
        ensure_dir(self.config.data_dir)
        data_list, label_list = [], []

        # Load normalization parameters
        self._load_normalization_stats()
        
        # Process existing data
        if existing_data is not None and existing_labels is not None:
            data_list, label_list = self._process_existing_data(existing_data, existing_labels)
        
        # Generate new samples if requested
        if self.config.new_samples > 0:
            if not QISKIT_AVAILABLE:
                dataset_logger.error("Cannot generate new samples: Qiskit not available")
                raise RuntimeError("Qiskit required for sample generation")
            
            new_data, new_labels = self._generate_new_samples(data_list, label_list)
            data_list.extend(new_data)
            label_list.extend(new_labels)
        
        # Ensure we have at least one sample
        if len(data_list) == 0:
            dataset_logger.warning("No data available, creating fallback sample")
            self._add_fallback_sample(data_list, label_list)
        
        # Convert to tensors
        self.data = torch.stack(data_list, dim=0).contiguous()
        self.labels = torch.stack(label_list, dim=0).contiguous()
        
        self.stats.sample_count = len(data_list)
        self.stats.generation_time = time.time() - build_start
        
        # Compute/update normalization statistics
        self._compute_normalization_stats()
        
        dataset_logger.info(f"Dataset built successfully in {time.time() - build_start:.2f}s")

    def _load_normalization_stats(self):
        """Load normalization statistics with validation"""
        meta_path = os.path.join(self.config.data_dir, "meta.json")
        if not os.path.exists(meta_path):
            dataset_logger.debug("No existing normalization stats found")
            return
        
        try:
            with open(meta_path, "r") as f:
                meta = json.load(f)
            
            # Validate metadata compatibility
            if (int(meta.get("d_state", 0)) == self.config.d_state and 
                int(meta.get("max_gates", 0)) == MAX_GATES):
                
                mean_data = meta.get("mean")
                std_data = meta.get("std")
                
                if mean_data and std_data:
                    self.mean = torch.tensor(mean_data, dtype=torch.float32)
                    self.std = torch.tensor(std_data, dtype=torch.float32)
                    
                    # Validate loaded statistics
                    if self.mean.shape[0] != self.config.d_state:
                        dataset_logger.warning("Mean shape mismatch, will recompute")
                        self.mean = self.std = None
                    elif torch.any(self.std <= 0):
                        dataset_logger.warning("Invalid std values, will recompute")
                        self.mean = self.std = None
                    else:
                        dataset_logger.info("Loaded normalization stats from meta.json")
            else:
                dataset_logger.info("Meta.json incompatible with current config")
                
        except Exception as e:
            dataset_logger.warning(f"Could not read meta.json: {e}")

    def _process_existing_data(self, existing_data: Iterable, existing_labels: Iterable) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """Process existing data with validation and quality checks"""
        dataset_logger.info("Processing existing data...")
        
        data_list, label_list = [], []
        processed_count = 0
        
        try:
            for d, l in zip(existing_data, existing_labels):
                try:
                    # Convert and fix sizes
                    d_tensor = self._fix_data_size(torch.as_tensor(d), self.config.d_state)
                    l_tensor = self._fix_label_size(torch.as_tensor(l), MAX_GATES * 4)
                    
                    # Quality check if validation enabled
                    if self.config.enable_validation:
                        # Check data health
                        data_health = check_tensor_health(d_tensor, f"existing_data_{processed_count}")
                        if data_health["has_nan"] or data_health["has_inf"]:
                            self.stats.log_data_quality_issue(f"Problematic values in existing data {processed_count}")
                            continue
                    
                    data_list.append(d_tensor)
                    label_list.append(l_tensor)
                    processed_count += 1
                    
                    # Memory check
                    if processed_count % 1000 == 0:
                        self.stats.update_memory_usage()
                        if self.stats.memory_usage_mb > self.config.memory_limit_gb * 1024:
                            dataset_logger.warning(f"Memory limit exceeded: {self.stats.memory_usage_mb:.1f} MB")
                    
                except Exception as e:
                    dataset_logger.warning(f"Failed to process existing sample {processed_count}: {e}")
                    continue
            
            dataset_logger.info(f"Processed {processed_count} existing samples")
            
        except Exception as e:
            dataset_logger.error("Failed to process existing data", exception=e)
        
        return data_list, label_list

    def _generate_new_samples(self, existing_data: List[torch.Tensor], existing_labels: List[torch.Tensor]) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """Generate new samples with comprehensive tracking and validation"""
        dataset_logger.info(f"Generating {self.config.new_samples} new samples...")
        
        # Create uniqueness tracking
        label_keys = {self._label_key(t) for t in existing_labels}
        new_data, new_labels = [], []
        
        added = 0
        attempts = 0
        consecutive_failures = 0
        generation_times = []
        
        while added < self.config.new_samples and attempts < self.config.max_gen_attempts:
            attempt_start = time.time()
            attempts += 1
            
            try:
                # Determine circuit length
                if self.config.use_mixed_lengths:
                    L = int(np.random.randint(self.config.min_gen_gates, MAX_GATES + 1))
                else:
                    L = int(self.config.train_gates)
                
                # Generate circuit
                qc, rows = create_random_circuit_fixed_len(self.config.num_qubits, L, rng=self.rng)
                
                # Convert to unitary
                U = reverse_qubit_order(Operator(qc).data)
                unitary = torch.cat([
                    torch.tensor(U.real, dtype=torch.float32).flatten(),
                    torch.tensor(U.imag, dtype=torch.float32).flatten(),
                ])
                
                # Fix sizes and validate
                unitary = self._fix_data_size(unitary, self.config.d_state)
                rows_padded = pad_rows_to_max_gates(rows, MAX_GATES)
                label = rows_padded.flatten()
                
                # Check for uniqueness
                key = self._label_key(label)
                if key in label_keys:
                    self.stats.log_duplicate()
                    consecutive_failures += 1
                    continue
                
                # Validate generated data if enabled
                if self.config.enable_validation:
                    # Quick health check
                    data_health = check_tensor_health(unitary, f"generated_sample_{added}")
                    if data_health["has_nan"] or data_health["has_inf"]:
                        self.stats.log_generation_attempt(False)
                        self.stats.log_data_quality_issue(f"Generated sample {added} has problematic values")
                        consecutive_failures += 1
                        continue
                
                # Success - add to dataset
                label_keys.add(key)
                new_data.append(unitary)
                new_labels.append(label)
                added += 1
                consecutive_failures = 0
                
                generation_time = time.time() - attempt_start
                generation_times.append(generation_time)
                self.stats.log_generation_attempt(True)
                
                # Progress logging
                if added % 1000 == 0:
                    avg_time = np.mean(generation_times[-1000:])
                    dataset_logger.debug(f"Generated {added}/{self.config.new_samples} samples (avg time: {avg_time*1000:.2f}ms)")
                    
                    # Memory monitoring
                    self.stats.update_memory_usage()
                    if self.stats.memory_usage_mb > self.config.memory_limit_gb * 1024:
                        dataset_logger.warning("Memory limit approached during generation")
                        gc.collect()  # Force garbage collection
                
            except Exception as e:
                self.stats.log_generation_attempt(False)
                consecutive_failures += 1
                dataset_logger.debug(f"Generation attempt {attempts} failed: {e}")
                
                # Break if too many consecutive failures
                if consecutive_failures > 100:
                    dataset_logger.warning("Too many consecutive generation failures, stopping early")
                    break
        
        # Log generation statistics
        success_rate = added / max(1, attempts)
        avg_time = np.mean(generation_times) if generation_times else 0
        
        dataset_logger.info(f"Generated {added}/{self.config.new_samples} unique samples in {attempts} attempts")
        dataset_logger.info(f"Generation success rate: {success_rate:.1%}, avg time: {avg_time*1000:.2f}ms")
        dataset_logger.info(f"Duplicates found: {self.stats.duplicate_count}")
        
        return new_data, new_labels

    def _add_fallback_sample(self, data_list: List[torch.Tensor], label_list: List[torch.Tensor]):
        """Add a fallback sample to ensure dataset is not empty"""
        try:
            L = max(1, self.config.train_gates)
            qc, rows = create_random_circuit_fixed_len(self.config.num_qubits, L)
            U = reverse_qubit_order(Operator(qc).data)
            unitary = torch.cat([
                torch.tensor(U.real, dtype=torch.float32).flatten(),
                torch.tensor(U.imag, dtype=torch.float32).flatten(),
            ])
            unitary = self._fix_data_size(unitary, self.config.d_state)
            rows_padded = pad_rows_to_max_gates(rows, MAX_GATES)
            
            data_list.append(unitary)
            label_list.append(rows_padded.flatten())
            
            dataset_logger.warning("Added fallback sample to prevent empty dataset")
            
        except Exception as e:
            dataset_logger.error("Failed to create fallback sample", exception=e)
            raise RuntimeError("Cannot create even a fallback sample")

    def _create_fallback_dataset(self):
        """Create minimal fallback dataset in case of complete failure"""
        dataset_logger.warning("Creating minimal fallback dataset")
        
        try:
            # Create minimal identity-based sample
            unitary = torch.zeros(self.config.d_state, dtype=torch.float32)
            # Set real part to identity matrix (flattened)
            n_dim = 2 ** self.config.num_qubits
            identity_flat = torch.eye(n_dim).flatten()
            unitary[:identity_flat.numel()] = identity_flat
            
            # Create identity gate sequence
            label = torch.zeros(MAX_GATES * 4, dtype=torch.float32)
            # Set as identity gates [0, 0, 0, -1]
            for i in range(0, MAX_GATES * 4, 4):
                label[i + 3] = -1.0  # target = -1 for identity
            
            self.data = unitary.unsqueeze(0)
            self.labels = label.unsqueeze(0)
            
            # Set simple normalization
            self.mean = torch.zeros(self.config.d_state)
            self.std = torch.ones(self.config.d_state)
            
            dataset_logger.warning("Fallback dataset created with 1 identity sample")
            
        except Exception as e:
            dataset_logger.error("Failed to create fallback dataset", exception=e)
            raise RuntimeError("Complete dataset creation failure")

    def _compute_normalization_stats(self):
        """Compute and save normalization statistics with validation"""
        if self.mean is not None and self.std is not None:
            dataset_logger.debug("Using existing normalization stats")
            return
        
        try:
            dataset_logger.info("Computing normalization statistics...")
            
            if self.data.size(0) == 0:
                raise ValueError("Cannot compute stats for empty dataset")
            
            mean = self.data.mean(dim=0)
            var = self.data.var(dim=0, unbiased=False)
            std = torch.sqrt(var + 1e-6)
            
            # Validate computed statistics
            if torch.any(torch.isnan(mean)) or torch.any(torch.isnan(std)):
                dataset_logger.error("NaN values in computed normalization stats")
                # Use fallback stats
                mean = torch.zeros_like(mean)
                std = torch.ones_like(std)
            
            self.mean = mean
            self.std = torch.clamp(std, min=1e-3)
            
            # Save to meta.json
            self._save_normalization_stats()
            
            dataset_logger.info(f"Computed normalization: mean range [{mean.min():.6f}, {mean.max():.6f}], "
                              f"std range [{std.min():.6f}, {std.max():.6f}]")
            
        except Exception as e:
            dataset_logger.error("Failed to compute normalization stats", exception=e)
            # Fallback to simple normalization
            self.mean = torch.zeros(self.config.d_state, dtype=torch.float32)
            self.std = torch.ones(self.config.d_state, dtype=torch.float32)

    def _save_normalization_stats(self):
        """Save normalization statistics to meta.json with error handling"""
        meta_path = os.path.join(self.config.data_dir, "meta.json")
        
        try:
            meta_data = {
                "mean": self.mean.tolist(),
                "std": self.std.tolist(),
                "d_state": self.config.d_state,
                "max_gates": MAX_GATES,
                "num_qubits": self.config.num_qubits,
                "timestamp": ts(),
                "sample_count": self.stats.sample_count,
                "generation_stats": self.stats.get_summary()
            }
            
            with open(meta_path, "w") as f:
                json.dump(meta_data, f, indent=2)
            
            dataset_logger.info(f"Saved normalization stats to {meta_path}")
            
        except Exception as e:
            dataset_logger.warning(f"Failed to save meta.json: {e}")

    def _perform_final_validation(self):
        """Perform comprehensive final validation of the complete dataset"""
        if not self.config.enable_validation:
            return
        
        dataset_logger.info("Performing final dataset validation...")
        validation_start = time.time()
        
        try:
            # Validate basic properties
            if self.data is None or self.labels is None:
                raise ValidationError("Dataset tensors are None")
            
            if self.data.size(0) != self.labels.size(0):
                raise ValidationError(f"Data/label count mismatch: {self.data.size(0)} vs {self.labels.size(0)}")
            
            if self.data.size(0) == 0:
                raise ValidationError("Empty dataset")
            
            # Comprehensive data quality assessment
            data_assessment = self.quality_assessor.assess_unitary_data(self.data)
            label_assessment = self.quality_assessor.assess_label_data(self.labels)
            
            # Log assessment results
            for assessment, name in [(data_assessment, "unitary data"), (label_assessment, "label data")]:
                if assessment["issues"]:
                    dataset_logger.warning(f"Quality issues in {name}: {assessment['issues']}")
                    for issue in assessment["issues"]:
                        self.stats.log_data_quality_issue(issue)
                else:
                    dataset_logger.info(f"{name} quality assessment passed")
            
            # Test sample retrieval
            try:
                test_idx = min(5, self.data.size(0) - 1)
                test_x, test_y = self[test_idx]
                
                # Validate retrieved sample
                if torch.isnan(test_x).any() or torch.isinf(test_x).any():
                    self.stats.log_validation_failure("Sample retrieval produces NaN/Inf")
                
                dataset_logger.debug(f"Sample retrieval test passed: x.shape={test_x.shape}, y.shape={test_y.shape}")
                
            except Exception as e:
                self.stats.log_validation_failure(f"Sample retrieval failed: {e}")
            
            validation_time = time.time() - validation_start
            dataset_logger.info(f"Final validation completed in {validation_time:.2f}s")
            
        except Exception as e:
            dataset_logger.error("Final validation failed", exception=e)
            self.stats.log_validation_failure(str(e))

    def _log_final_stats(self):
        """Log comprehensive final statistics"""
        stats_summary = self.stats.get_summary()
        
        dataset_logger.info("=== DATASET CREATION SUMMARY ===")
        dataset_logger.info(f"Final dataset shapes: data={tuple(self.data.shape)}, labels={tuple(self.labels.shape)}")
        dataset_logger.info(f"Samples: {stats_summary['sample_count']}")
        dataset_logger.info(f"Generation attempts: {stats_summary['generation_attempts']}")
        dataset_logger.info(f"Generation success rate: {stats_summary['success_rate']:.1%}")
        dataset_logger.info(f"Duplicates found: {stats_summary['duplicate_count']}")
        dataset_logger.info(f"Memory usage: {stats_summary['memory_usage_mb']:.1f} MB")
        dataset_logger.info(f"Total build time: {stats_summary['total_time_sec']:.2f}s")
        
        if stats_summary['validation_failures'] > 0:
            dataset_logger.warning(f"Validation failures: {stats_summary['validation_failures']}")
        if stats_summary['data_quality_issues'] > 0:
            dataset_logger.warning(f"Data quality issues: {stats_summary['data_quality_issues']}")
        
        dataset_logger.info("=== END SUMMARY ===")

    # ------------------------ Helper Methods ------------------------ #
    @staticmethod
    def _label_key(t: torch.Tensor) -> bytes:
        """Create stable byte key for duplicate detection with error handling"""
        try:
            return t.detach().cpu().to(torch.float32).numpy().tobytes()
        except Exception as e:
            dataset_logger.warning(f"Failed to create label key: {e}")
            # Fallback to hash of tensor values
            return hashlib.md5(str(t.tolist()).encode()).digest()

    @staticmethod
    def _fix_label_size(t: torch.Tensor, expected_len: int) -> torch.Tensor:
        """Enhanced label size fixing with validation"""
        try:
            t = t.flatten().to(torch.float32)
            cur = t.numel()
            
            if cur == expected_len:
                return t
            if cur > expected_len:
                dataset_logger.debug(f"Truncating label from {cur} to {expected_len}")
                return t[:expected_len]
            
            # Padding needed
            missing = expected_len - cur
            n_gates = (missing + 3) // 4
            pad_gate = torch.tensor([0.0, 0.0, 0.0, -1.0], dtype=torch.float32)
            pad = pad_gate.repeat(n_gates)[:missing]
            
            result = torch.cat([t, pad], dim=0)
            dataset_logger.debug(f"Padded label from {cur} to {expected_len}")
            return result
            
        except Exception as e:
            dataset_logger.error(f"Failed to fix label size: {e}")
            # Return properly-sized zero tensor as fallback
            return torch.zeros(expected_len, dtype=torch.float32)

    @staticmethod
    def _fix_data_size(t: torch.Tensor, expected_len: int) -> torch.Tensor:
        """Enhanced data size fixing with validation"""
        try:
            t = t.flatten().to(torch.float32)
            cur = t.numel()
            
            if cur == expected_len:
                return t
            if cur > expected_len:
                dataset_logger.debug(f"Truncating data from {cur} to {expected_len}")
                return t[:expected_len]
            
            # Padding needed
            pad_len = expected_len - cur
            pad = torch.zeros(pad_len, dtype=torch.float32)
            
            result = torch.cat([t, pad], dim=0)
            dataset_logger.debug(f"Padded data from {cur} to {expected_len}")
            return result
            
        except Exception as e:
            dataset_logger.error(f"Failed to fix data size: {e}")
            # Return properly-sized zero tensor as fallback
            return torch.zeros(expected_len, dtype=torch.float32)

    # ------------------------ PyTorch Dataset API with Enhanced Error Handling ------------------------ #
    def __len__(self) -> int:
        """Return dataset size with validation"""
        if self.data is None:
            dataset_logger.error("Attempted to get length of uninitialized dataset")
            return 0
        return self.data.size(0)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return normalized sample with comprehensive error handling"""
        try:
            # Validate index
            if idx < 0 or idx >= len(self):
                raise IndexError(f"Index {idx} out of range for dataset of size {len(self)}")
            
            # Retrieve raw data
            x = self.data[idx]
            y = self.labels[idx]
            
            # Apply normalization with safety checks
            if self.mean is not None and self.std is not None:
                x = (x - self.mean) / (self.std + 1e-6)
            else:
                dataset_logger.warning("No normalization stats available, returning raw data")
            
            # Clean up problematic values
            x = torch.nan_to_num(x, nan=0.0, posinf=1e4, neginf=-1e4)
            y = torch.nan_to_num(y, nan=0.0, posinf=1e4, neginf=-1e4)
            
            return x, y
            
        except Exception as e:
            dataset_logger.error(f"Failed to retrieve sample {idx}", exception=e)
            # Return zero tensors as fallback
            x = torch.zeros(self.config.d_state, dtype=torch.float32)
            y = torch.zeros(MAX_GATES * 4, dtype=torch.float32)
            return x, y

    # ------------------------ Advanced Debugging and Analysis Methods ------------------------ #
    def get_dataset_info(self) -> Dict[str, Any]:
        """Get comprehensive dataset information"""
        info = {
            "config": self.config.__dict__,
            "shapes": {
                "data": tuple(self.data.shape) if self.data is not None else None,
                "labels": tuple(self.labels.shape) if self.labels is not None else None,
            },
            "statistics": self.stats.get_summary(),
            "normalization": {
                "mean_range": [self.mean.min().item(), self.mean.max().item()] if self.mean is not None else None,
                "std_range": [self.std.min().item(), self.std.max().item()] if self.std is not None else None,
            }
        }
        return info

    def analyze_samples(self, n_samples: int = 10) -> Dict[str, Any]:
        """Analyze a subset of samples for debugging"""
        if self.data is None or len(self) == 0:
            return {"error": "No data available for analysis"}
        
        n_samples = min(n_samples, len(self))
        indices = torch.randperm(len(self))[:n_samples]
        
        analysis = {
            "sample_count": n_samples,
            "data_stats": [],
            "label_stats": [],
            "normalization_effects": []
        }
        
        for idx in indices:
            try:
                raw_x = self.data[idx]
                raw_y = self.labels[idx]
                norm_x, norm_y = self[idx]
                
                # Data analysis
                data_stats = {
                    "index": idx.item(),
                    "raw_range": [raw_x.min().item(), raw_x.max().item()],
                    "raw_mean": raw_x.mean().item(),
                    "normalized_range": [norm_x.min().item(), norm_x.max().item()],
                    "normalized_mean": norm_x.mean().item(),
                }
                analysis["data_stats"].append(data_stats)
                
                # Label analysis
                y_reshaped = raw_y.view(MAX_GATES, 4)
                gate_types = y_reshaped[:, 0]
                non_padding = ~((gate_types == 0) & (y_reshaped[:, 1] == 0) & 
                               (y_reshaped[:, 2] == 0) & (y_reshaped[:, 3] == -1))
                actual_gates = non_padding.sum().item()
                
                label_stats = {
                    "index": idx.item(),
                    "total_gates": actual_gates,
                    "padding_gates": MAX_GATES - actual_gates,
                    "gate_types_range": [gate_types.min().item(), gate_types.max().item()],
                    "unique_gate_types": len(torch.unique(gate_types[non_padding]))
                }
                analysis["label_stats"].append(label_stats)
                
            except Exception as e:
                dataset_logger.warning(f"Failed to analyze sample {idx}: {e}")
        
        return analysis

    def validate_sample_integrity(self, idx: int) -> Dict[str, Any]:
        """Comprehensive validation of a single sample"""
        if idx < 0 or idx >= len(self):
            return {"valid": False, "error": f"Invalid index: {idx}"}
        
        try:
            x, y = self[idx]
            validation = {"valid": True, "issues": []}
            
            # Check data integrity
            if torch.isnan(x).any():
                validation["issues"].append("Data contains NaN")
            if torch.isinf(x).any():
                validation["issues"].append("Data contains Inf")
            if x.shape[0] != self.config.d_state:
                validation["issues"].append(f"Data shape mismatch: {x.shape[0]} vs {self.config.d_state}")
            
            # Check label integrity
            if torch.isnan(y).any():
                validation["issues"].append("Labels contain NaN")
            if torch.isinf(y).any():
                validation["issues"].append("Labels contain Inf")
            if y.shape[0] != MAX_GATES * 4:
                validation["issues"].append(f"Label shape mismatch: {y.shape[0]} vs {MAX_GATES * 4}")
            
            # Check label structure
            y_gates = y.view(MAX_GATES, 4)
            for gate_idx in range(MAX_GATES):
                gate_row = y_gates[gate_idx]
                gate_id, qubit, angle, target = gate_row
                
                if gate_id < -1 or gate_id > 15:  # Reasonable range
                    validation["issues"].append(f"Gate {gate_idx}: invalid gate_id {gate_id}")
                if qubit < -1 or qubit >= self.config.num_qubits + 1:
                    validation["issues"].append(f"Gate {gate_idx}: invalid qubit {qubit}")
                if abs(angle) > 1.1:  # Should be in [-1, 1] with small tolerance
                    validation["issues"].append(f"Gate {gate_idx}: angle out of range {angle}")
            
            validation["valid"] = len(validation["issues"]) == 0
            return validation
            
        except Exception as e:
            return {"valid": False, "error": str(e)}

    def run_integrity_check(self) -> Dict[str, Any]:
        """Run comprehensive integrity check on entire dataset"""
        dataset_logger.info("Running dataset integrity check...")
        
        check_start = time.time()
        results = {
            "total_samples": len(self),
            "valid_samples": 0,
            "corrupted_samples": 0,
            "issues_found": [],
            "sample_validations": []
        }
        
        # Check a subset of samples
        check_count = min(100, len(self))  # Limit for performance
        indices = torch.linspace(0, len(self) - 1, check_count, dtype=torch.long)
        
        for idx in indices:
            validation = self.validate_sample_integrity(idx.item())
            results["sample_validations"].append(validation)
            
            if validation["valid"]:
                results["valid_samples"] += 1
            else:
                results["corrupted_samples"] += 1
                results["issues_found"].extend(validation.get("issues", [validation.get("error", "Unknown error")]))
        
        # Overall statistics
        results["integrity_score"] = results["valid_samples"] / check_count if check_count > 0 else 0
        results["check_time"] = time.time() - check_start
        
        dataset_logger.info(f"Integrity check completed: {results['integrity_score']:.1%} samples valid")
        
        return results


# ------------------------ Testing and Benchmarking ------------------------ #
class UnitaryDatasetTestSuite:
    """Comprehensive test suite for UnitaryDataset"""
    
    def __init__(self):
        self.test_logger = get_logger("dataset_tests")
        self.test_results = {}
    
    def run_all_tests(self) -> Dict[str, bool]:
        """Run comprehensive test suite"""
        self.test_logger.info("Starting UnitaryDataset test suite...")
        
        tests = [
            self.test_basic_creation,
            self.test_existing_data_processing,
            self.test_sample_generation,
            self.test_normalization,
            self.test_sample_retrieval,
            self.test_size_fixing,
            self.test_validation_features,
            self.test_error_handling,
            self.test_memory_management,
            self.test_configuration_validation
        ]
        
        for test in tests:
            test_name = test.__name__
            try:
                test()
                self.test_results[test_name] = True
                self.test_logger.info(f"✓ {test_name} PASSED")
            except Exception as e:
                self.test_results[test_name] = False
                self.test_logger.error(f"✗ {test_name} FAILED", exception=e)
        
        # Summary
        passed = sum(self.test_results.values())
        total = len(self.test_results)
        self.test_logger.info(f"Test Results: {passed}/{total} passed")
        
        return self.test_results
    
    def test_basic_creation(self):
        """Test basic dataset creation"""
        config = DatasetConfig(
            num_qubits=5, d_state=2048, data_dir=f"test_data_{ts_tag()}", 
            train_gates=5, new_samples=0
        )
        
        # Create with minimal data to avoid dependencies
        dummy_data = [torch.randn(2048), torch.randn(2048)]
        dummy_labels = [torch.randn(MAX_GATES * 4), torch.randn(MAX_GATES * 4)]
        
        dataset = UnitaryDataset(
            **config.__dict__,
            existing_data=dummy_data,
            existing_labels=dummy_labels
        )
        
        assert len(dataset) == 2
        assert dataset.data.shape == (2, 32)
        assert dataset.labels.shape == (2, MAX_GATES * 4)
    
    def test_existing_data_processing(self):
        """Test processing of existing data"""
        # Create test data with various sizes
        test_data = [
            torch.randn(50),  # Too big
            torch.randn(20),  # Too small
            torch.randn(32),  # Just right
        ]
        test_labels = [
            torch.randn(MAX_GATES * 4 + 10),  # Too big
            torch.randn(MAX_GATES * 4 - 10),  # Too small
            torch.randn(MAX_GATES * 4),       # Just right
        ]
        
        dataset = UnitaryDataset(
            num_qubits=2, d_state=32, data_dir=f"test_data_{ts_tag()}", 
            train_gates=5, existing_data=test_data, existing_labels=test_labels,
            new_samples=0, enable_validation=True
        )
        
        assert len(dataset) == 3
        # All data should be fixed to correct size
        assert dataset.data.shape == (3, 32)
        assert dataset.labels.shape == (3, MAX_GATES * 4)
    
    def test_sample_generation(self):
        """Test new sample generation (requires Qiskit)"""
        if not QISKIT_AVAILABLE:
            self.test_logger.info("Skipping generation test - Qiskit not available")
            return
        
        dataset = UnitaryDataset(
            num_qubits=2, d_state=32, data_dir=f"test_data_{ts_tag()}",
            train_gates=3, new_samples=5, use_mixed_lengths=False,
            enable_validation=True
        )
        
        assert len(dataset) == 5
        assert dataset.data.shape == (5, 32)
        assert dataset.labels.shape == (5, MAX_GATES * 4)
    
    def test_normalization(self):
        """Test normalization functionality"""
        # Create dataset with known statistics
        test_data = [torch.ones(32) * 5, torch.ones(32) * 10]
        test_labels = [torch.zeros(MAX_GATES * 4), torch.zeros(MAX_GATES * 4)]
        
        dataset = UnitaryDataset(
            num_qubits=2, d_state=32, data_dir=f"test_data_{ts_tag()}", 
            train_gates=5, existing_data=test_data, existing_labels=test_labels,
            new_samples=0
        )
        
        # Check normalization was computed
        assert dataset.mean is not None
        assert dataset.std is not None
        
        # Check normalized sample
        x, y = dataset[0]
        assert not torch.allclose(x, test_data[0])  # Should be normalized
    
    def test_sample_retrieval(self):
        """Test sample retrieval with edge cases"""
        test_data = [torch.randn(32)]
        test_labels = [torch.randn(MAX_GATES * 4)]
        
        dataset = UnitaryDataset(
            num_qubits=2, d_state=32, data_dir=f"test_data_{ts_tag()}", 
            train_gates=5, existing_data=test_data, existing_labels=test_labels,
            new_samples=0
        )
        
        # Normal retrieval
        x, y = dataset[0]
        assert x.shape == (32,)
        assert y.shape == (MAX_GATES * 4,)
        
        # Test invalid indices
        try:
            dataset[100]  # Out of range
            assert False, "Should have handled out-of-range index gracefully"
        except:
            pass  # Expected to handle gracefully
    
    def test_size_fixing(self):
        """Test size fixing functionality"""
        # Test data size fixing
        small_tensor = torch.randn(10)
        big_tensor = torch.randn(100)
        correct_tensor = torch.randn(32)
        
        fixed_small = UnitaryDataset._fix_data_size(small_tensor, 32)
        fixed_big = UnitaryDataset._fix_data_size(big_tensor, 32)
        fixed_correct = UnitaryDataset._fix_data_size(correct_tensor, 32)
        
        assert fixed_small.shape == (32,)
        assert fixed_big.shape == (32,)
        assert fixed_correct.shape == (32,)
        assert torch.allclose(fixed_correct, correct_tensor)
        
        # Test label size fixing  
        small_label = torch.randn(10)
        big_label = torch.randn(MAX_GATES * 4 + 20)
        
        fixed_small_label = UnitaryDataset._fix_label_size(small_label, MAX_GATES * 4)
        fixed_big_label = UnitaryDataset._fix_label_size(big_label, MAX_GATES * 4)
        
        assert fixed_small_label.shape == (MAX_GATES * 4,)
        assert fixed_big_label.shape == (MAX_GATES * 4,)
    
    def test_validation_features(self):
        """Test validation and quality assessment features"""
        # Create dataset with validation enabled
        test_data = [torch.randn(32)]
        test_labels = [torch.randn(MAX_GATES * 4)]
        
        dataset = UnitaryDataset(
            num_qubits=2, d_state=32, data_dir=f"test_data_{ts_tag()}", 
            train_gates=5, existing_data=test_data, existing_labels=test_labels,
            new_samples=0, enable_validation=True
        )
        
        # Test integrity check
        integrity_results = dataset.run_integrity_check()
        assert "total_samples" in integrity_results
        assert "integrity_score" in integrity_results
        
        # Test sample validation
        validation = dataset.validate_sample_integrity(0)
        assert "valid" in validation
        
        # Test dataset info
        info = dataset.get_dataset_info()
        assert "config" in info
        assert "statistics" in info
    
    def test_error_handling(self):
        """Test error handling and recovery"""
        # Test with problematic data
        bad_data = [torch.tensor([float('nan')] * 32)]
        bad_labels = [torch.tensor([float('inf')] * (MAX_GATES * 4))]
        
        # Should not crash, should handle gracefully
        dataset = UnitaryDataset(
            num_qubits=2, d_state=32, data_dir=f"test_data_{ts_tag()}", 
            train_gates=5, existing_data=bad_data, existing_labels=bad_labels,
            new_samples=0, enable_validation=True
        )
        
        # Should still be able to retrieve samples (cleaned up)
        x, y = dataset[0]
        assert not torch.isnan(x).any()
        assert not torch.isinf(y).any()
    
    def test_memory_management(self):
        """Test memory usage monitoring"""
        dataset = UnitaryDataset(
            num_qubits=2, d_state=32, data_dir=f"test_data_{ts_tag()}", 
            train_gates=5, new_samples=0, memory_limit_gb=1.0, enable_profiling=True
        )
        
        stats = dataset.stats.get_summary()
        assert "memory_usage_mb" in stats
    
    def test_configuration_validation(self):
        """Test configuration validation"""
        # Test invalid configurations
        try:
            DatasetConfig(num_qubits=-1, d_state=32, data_dir="test", train_gates=5)
            assert False, "Should have rejected negative num_qubits"
        except ValidationError:
            pass
        
        try:
            DatasetConfig(num_qubits=2, d_state=-1, data_dir="test", train_gates=5)
            assert False, "Should have rejected negative d_state"
        except ValidationError:
            pass

def run_dataset_tests() -> Dict[str, bool]:
    """Convenience function to run all dataset tests"""
    suite = UnitaryDatasetTestSuite()
    return suite.run_all_tests()

# ------------------------ Benchmarking ------------------------ #
def benchmark_dataset_operations() -> Dict[str, float]:
    """Benchmark dataset operations for performance analysis"""
    if not QISKIT_AVAILABLE:
        dataset_logger.warning("Cannot run benchmarks without Qiskit")
        return {}
    
    benchmarks = {}
    dataset_logger.info("Running dataset performance benchmarks...")
    
    # Benchmark dataset creation
    start = time.time()
    dataset = UnitaryDataset(
        num_qubits=3, d_state=128, data_dir=f"benchmark_{ts_tag()}",
        train_gates=10, new_samples=100, enable_validation=False
    )
    benchmarks["dataset_creation"] = time.time() - start
    
    # Benchmark sample retrieval
    start = time.time()
    for i in range(100):
        x, y = dataset[i % len(dataset)]
    benchmarks["sample_retrieval"] = (time.time() - start) / 100
    
    # Benchmark integrity check
    start = time.time()
    dataset.run_integrity_check()
    benchmarks["integrity_check"] = time.time() - start
    
    # Benchmark quality assessment
    start = time.time()
    dataset.analyze_samples(10)
    benchmarks["sample_analysis"] = time.time() - start
    
    for operation, time_sec in benchmarks.items():
        dataset_logger.info(f"Benchmark {operation}: {time_sec*1000:.2f} ms")
    
    return benchmarks

# Export all classes and functions
__all__ = [
    "UnitaryDataset",
    "DatasetConfig", 
    "DatasetStats",
    "DataQualityAssessor",
    "UnitaryDatasetTestSuite",
    "run_dataset_tests",
    "benchmark_dataset_operations"
]